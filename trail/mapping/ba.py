"""Bundle adjustment: 6-DoF capture poses + 3D points (numpy only; Levenberg-Marquardt, Huber weights, the points
eliminated by a Schur complement, dense reduced camera system).

Unknowns: per active capture the camera centre C (3, world ENU) and a rotation increment w (world frame,
R <- exp(w) R); per point (landmark or tree) X (3). Inactive captures are held (sliding window online; none for a full
adjustment). Points observed only by inactive captures are held too.

Factors (residuals divided by their sigma; Huber k on the normalised residual of point observations, priors Gaussian
unless huber_prior is set):
  GPS        C[E, N] - GPS tag                                    sigma_gps (m)
  altitude   C[U] - GPS altitude                                  sigma_alt (m)
  GPS step   (C_k - C_k-1) - (tag_k - tag_k-1), E N U              sigma_step x max(1, dt / 2 s), sigma_step_alt for U
  attitude   log(R . R_prior^T)                                   sigma_att (rad); R_prior = DLS attitude x mount
  point obs  projection(R, C, X) - observed pixel                 per observation sigma (px)
"""
import numpy as np

from .geom import skew, so3_exp, so3_log


def _huber_w(nr, k):
    if not np.isfinite(k):
        return np.ones_like(nr)
    return np.where(nr <= k, 1.0, k / np.maximum(nr, 1e-12))


def _huber_cost(nr, k):
    if not np.isfinite(k):
        return 0.5 * nr ** 2
    return np.where(nr <= k, 0.5 * nr ** 2, k * nr - 0.5 * k * k)


def _JtWJ(J1, w, J2):
    """sum_d J1[m, d, i] w[m] J2[m, d, j] -> (m, i, j) (batched matmul; np.einsum is slow for these shapes)."""
    return np.matmul(np.transpose(J1, (0, 2, 1)) * w[:, None, None], J2)


def _JtWr(J, w, r):
    """sum_d J[m, d, i] w[m] r[m, d] -> (m, i)."""
    return (J * (w[:, None] * r)[:, :, None]).sum(1)


def _mv(A, v):
    """A[m] @ v[m] -> (m, i)."""
    return np.matmul(A, v[:, :, None])[:, :, 0]


def _acc(out, idx, vals):
    """out[idx] += vals for repeated idx (first axis), via bincount (much faster than np.add.at)."""
    if not len(idx):
        return
    k = int(np.prod(out.shape[1:]))
    lin = (np.asarray(idx)[:, None] * k + np.arange(k)[None]).ravel()
    out += np.bincount(lin, weights=np.asarray(vals).reshape(-1), minlength=out.size).reshape(out.shape)


def _acc2(out, i, j, vals):
    """out[i, j] += vals (out (A, A, ...)), via bincount."""
    if not len(i):
        return
    A = out.shape[0]
    k = int(np.prod(out.shape[2:]))
    lin = ((np.asarray(i) * A + np.asarray(j))[:, None] * k + np.arange(k)[None]).ravel()
    out += np.bincount(lin, weights=np.asarray(vals).reshape(-1), minlength=out.size).reshape(out.shape)


class _BlockAcc:
    """Accumulates (i, j, 6 x 6 block) contributions; one bincount builds the dense (A, A, 6, 6) array."""

    def __init__(self, A):
        self.A, self.lin, self.val = A, [], []

    def add(self, i, j, vals):
        if len(i):
            self.lin.append(((np.asarray(i) * self.A + np.asarray(j))[:, None] * 36 + np.arange(36)[None]).ravel())
            self.val.append(np.asarray(vals).reshape(-1))

    def dense(self):
        A = self.A
        if not self.lin:
            return np.zeros((A, A, 6, 6))
        return np.bincount(np.concatenate(self.lin), np.concatenate(self.val), minlength=A * A * 36).reshape(A, A, 6, 6)


class Problem:
    """Captures (C, R, priors) and points (X) with observations; arrays are updated in place by solve()."""

    def __init__(self, cam, cfg):
        self.cam, self.cfg = cam, cfg
        self.C = np.zeros((0, 3))
        self.R = np.zeros((0, 3, 3))
        self.Rp = np.zeros((0, 3, 3))
        self.G = np.zeros((0, 3))          # GPS tag E, N, altitude
        self.t = np.zeros(0)
        self.X = np.zeros((0, 3))
        self.obs_cam = np.zeros(0, int)
        self.obs_pt = np.zeros(0, int)
        self.obs_uv = np.zeros((0, 2))
        self.obs_sig = np.zeros(0)
        self.pt_alive = np.zeros(0, bool)

    # ---- building ----------------------------------------------------------------------------------------------------
    def add_camera(self, C, R, Rp, G, t):
        self.C = np.vstack([self.C, C])
        self.R = np.concatenate([self.R, R[None]])
        self.Rp = np.concatenate([self.Rp, Rp[None]])
        self.G = np.vstack([self.G, G])
        self.t = np.r_[self.t, t]
        return len(self.C) - 1

    def add_points(self, X):
        X = np.asarray(X, float).reshape(-1, 3)
        i0 = len(self.X)
        self.X = np.vstack([self.X, X])
        self.pt_alive = np.r_[self.pt_alive, np.ones(len(X), bool)]
        return np.arange(i0, i0 + len(X))

    def add_obs(self, cams, pts, uv, sig):
        self.obs_cam = np.r_[self.obs_cam, np.asarray(cams, int)]
        self.obs_pt = np.r_[self.obs_pt, np.asarray(pts, int)]
        self.obs_uv = np.vstack([self.obs_uv, np.asarray(uv, float).reshape(-1, 2)])
        self.obs_sig = np.r_[self.obs_sig, np.broadcast_to(np.asarray(sig, float), (len(np.atleast_1d(cams)),))]

    def drop_obs(self, mask):
        keep = ~mask
        self.obs_cam, self.obs_pt = self.obs_cam[keep], self.obs_pt[keep]
        self.obs_uv, self.obs_sig = self.obs_uv[keep], self.obs_sig[keep]

    # ---- residuals ---------------------------------------------------------------------------------------------------
    def reproj(self, sel=None):
        """Residuals (m, 2) in px (prediction - observation) and depths for observations sel (default all)."""
        sel = np.arange(len(self.obs_cam)) if sel is None else sel
        ci, pi = self.obs_cam[sel], self.obs_pt[sel]
        uv, z = self.cam.project(self.C[ci], self.R[ci], self.X[pi])
        return uv - self.obs_uv[sel], z

    # ---- solve -------------------------------------------------------------------------------------------------------
    def solve(self, active, iters, fixed_points=None, lam0=1e-3):
        """LM over the active captures and every live point they observe. Returns a dict of statistics."""
        cfg, cam = self.cfg, self.cam
        active = np.asarray(sorted(set(int(a) for a in active)), int)
        nC = len(self.C)
        A = len(active)
        if A == 0:
            return dict(iters=0)
        amap = np.full(nC, -1)
        amap[active] = np.arange(A)
        obs_act = amap[self.obs_cam] >= 0
        pts = np.unique(self.obs_pt[obs_act])
        pts = pts[self.pt_alive[pts]]
        if fixed_points is not None:
            pts = np.setdiff1d(pts, fixed_points)
        pmap = np.full(len(self.X), -1)
        pmap[pts] = np.arange(len(pts))
        osel = np.nonzero(pmap[self.obs_pt] >= 0)[0]
        oc = amap[self.obs_cam[osel]]            # active index or -1
        op = pmap[self.obs_pt[osel]]
        sig = self.obs_sig[osel]
        P = len(pts)
        k = cfg["huber"]
        kp = cfg.get("huber_prior") or np.inf   # priors are Gaussian unless huber_prior is set
        # step factors touching the active set
        j1 = np.arange(1, nC)
        steps = j1[(amap[1:] >= 0) | (amap[:-1] >= 0)] if nC > 1 else np.zeros(0, int)
        lam = lam0
        stats = dict(cameras=A, points=P, observations=len(osel))

        def camera_factors():
            """Prior residuals (list of (r (q, d), [(J (q, d, 6), cam index in active or -1)]))."""
            out = []
            C, R, Rp, G = self.C, self.R, self.Rp, self.G
            a = active
            Jg = np.zeros((A, 2, 6))
            Jg[:, 0, 0] = Jg[:, 1, 1] = 1 / cfg["sigma_gps"]
            out.append(((C[a, :2] - G[a, :2]) / cfg["sigma_gps"], [(Jg, np.arange(A))]))
            Ja = np.zeros((A, 1, 6))
            Ja[:, 0, 2] = 1 / cfg["sigma_alt"]
            out.append((((C[a, 2] - G[a, 2]) / cfg["sigma_alt"])[:, None], [(Ja, np.arange(A))]))
            Jr = np.zeros((A, 3, 6))
            Jr[:, :, 3:] = np.eye(3) / cfg["sigma_att"]
            out.append((so3_log(R[a] @ np.transpose(Rp[a], (0, 2, 1))) / cfg["sigma_att"], [(Jr, np.arange(A))]))
            if len(steps):
                f = np.maximum(1.0, (self.t[steps] - self.t[steps - 1]) / 2.0)
                s = np.array([cfg["sigma_step"], cfg["sigma_step"], cfg["sigma_step_alt"]])[None] * f[:, None]
                d = (C[steps] - C[steps - 1]) - (G[steps] - G[steps - 1])
                J = np.zeros((len(steps), 3, 6))
                J[:, :, :3] = np.eye(3)[None] / s[:, :, None]
                out.append((d / s, [(J, amap[steps]), (-J, amap[steps - 1])]))
            return out

        def total_cost():
            r, _ = self.reproj(osel)
            nr = np.linalg.norm(r, axis=1) / sig
            c = float(_huber_cost(nr, k).sum())
            for rr, _ in camera_factors():
                c += float(_huber_cost(np.linalg.norm(rr, axis=1), kp).sum())
            return c

        cost = total_cost()
        stats["cost0"] = round(cost, 2)
        it = 0
        for it in range(1, iters + 1):
            # ---- point observations
            ci_all, pi_all = self.obs_cam[osel], self.obs_pt[osel]
            R_o, C_o, X_o = self.R[ci_all], self.C[ci_all], self.X[pi_all]
            d = X_o - C_o
            xc = _mv(np.transpose(R_o, (0, 2, 1)), d)
            z = np.where(np.abs(xc[:, 2]) < 1e-6, 1e-6, xc[:, 2])
            uvp = np.stack([cam.fx * xc[:, 0] / z + cam.cx, cam.fy * xc[:, 1] / z + cam.cy], 1)
            r = (uvp - self.obs_uv[osel]) / sig[:, None]
            nr = np.linalg.norm(r, axis=1)
            w = _huber_w(nr, k)
            Jpi = np.zeros((len(osel), 2, 3))
            Jpi[:, 0, 0] = cam.fx / z
            Jpi[:, 0, 2] = -cam.fx * xc[:, 0] / z ** 2
            Jpi[:, 1, 1] = cam.fy / z
            Jpi[:, 1, 2] = -cam.fy * xc[:, 1] / z ** 2
            Jpi /= sig[:, None, None]
            Rt = np.transpose(R_o, (0, 2, 1))
            Jp = Jpi @ Rt                                           # d r / d X
            Jw = Jpi @ (Rt @ skew(d))                               # d r / d w
            Jc = np.concatenate([-Jp, Jw], 2)                       # d r / d (C, w)
            Hpp = np.zeros((P, 3, 3))
            _acc(Hpp, op, _JtWJ(Jp, w, Jp))
            gp = np.zeros((P, 3))
            _acc(gp, op, _JtWr(Jp, w, r))
            act_o = oc >= 0
            Hacc = _BlockAcc(A)
            gc = np.zeros((A, 6))
            Hacc.add(oc[act_o], oc[act_o], _JtWJ(Jc[act_o], w[act_o], Jc[act_o]))
            _acc(gc, oc[act_o], _JtWr(Jc[act_o], w[act_o], r[act_o]))
            Wo = _JtWJ(Jc[act_o], w[act_o], Jp[act_o])   # (ma, 6, 3)
            # ---- camera factors
            for rr, blocks in camera_factors():
                wn = _huber_w(np.linalg.norm(rr, axis=1), kp)
                for J1, c1 in blocks:
                    v1 = c1 >= 0
                    _acc(gc, c1[v1], _JtWr(J1[v1], wn[v1], rr[v1]))
                    for J2, c2 in blocks:
                        v = v1 & (c2 >= 0)
                        Hacc.add(c1[v], c2[v], _JtWJ(J1[v], wn[v], J2[v]))
            # ---- Schur complement over the points
            Hpp_d = Hpp + (1e-6 + lam * np.einsum("pii->pi", Hpp))[:, :, None] * np.eye(3)[None]
            Hinv = np.linalg.inv(Hpp_d)
            oa = np.nonzero(act_o)[0]
            pa = op[oa]
            ca = oc[oa]
            T = Wo @ Hinv[pa]                                       # (ma, 6, 3)
            _acc(gc, ca, -_mv(T, gp[pa]))
            order = np.argsort(pa, kind="stable")
            ps = pa[order]
            if len(ps):
                starts = np.r_[0, np.nonzero(np.diff(ps))[0] + 1]
                counts = np.diff(np.r_[starts, len(ps)])
                grp = np.repeat(np.arange(len(starts)), counts)
                pos = np.arange(len(ps)) - starts[grp]
                for dd in range(int(counts.max())):
                    sel = np.nonzero(pos + dd < counts[grp])[0]
                    o1, o2 = order[sel], order[sel + dd]
                    B = np.matmul(T[o1], np.transpose(Wo[o2], (0, 2, 1)))
                    Hacc.add(ca[o1], ca[o2], -B)
                    if dd:
                        Hacc.add(ca[o2], ca[o1], -np.transpose(B, (0, 2, 1)))
            Hcc = Hacc.dense()
            S = Hcc.transpose(0, 2, 1, 3).reshape(6 * A, 6 * A)
            g = gc.reshape(-1)
            accepted = False
            for _ in range(6):
                Sd = S + np.diag(lam * np.diag(S) + 1e-9)
                try:
                    dc = np.linalg.solve(Sd, -g).reshape(A, 6)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                # back-substitution for the points
                rhs = gp.copy()
                _acc(rhs, pa, _mv(np.transpose(Wo, (0, 2, 1)), dc[ca]))
                dp = -_mv(Hinv, rhs)
                # back up only what this step changes (a full copy would grow with the flight)
                C0, R0, X0 = self.C[active].copy(), self.R[active].copy(), self.X[pts].copy()
                self.C[active] += dc[:, :3]
                self.R[active] = so3_exp(dc[:, 3:]) @ self.R[active]
                self.X[pts] += dp
                newc = total_cost()
                if newc <= cost:
                    accepted = True
                    lam = max(lam / 3, 1e-7)
                    break
                self.C[active], self.R[active], self.X[pts] = C0, R0, X0
                lam *= 6
            if not accepted:
                break
            step = max(np.abs(dc).max(), np.abs(dp).max() if len(dp) else 0.0)
            rel = (cost - newc) / max(cost, 1e-9)
            cost = newc
            if step < 1e-4 or rel < 1e-6:
                break
        stats.update(iters=it, cost=round(cost, 2))
        return stats

    def refine_points(self, pts=None, iters=2):
        """Gauss-Newton on points only, cameras held (each point independent: batched 3 x 3 solves)."""
        cam, k = self.cam, self.cfg["huber"]
        pts = np.nonzero(self.pt_alive)[0] if pts is None else np.asarray(pts, int)
        if not len(pts):
            return 0
        pmap = np.full(len(self.X), -1)
        pmap[pts] = np.arange(len(pts))
        osel = np.nonzero(pmap[self.obs_pt] >= 0)[0]
        op = pmap[self.obs_pt[osel]]
        sig = self.obs_sig[osel]
        ci = self.obs_cam[osel]
        R_o, C_o = self.R[ci], self.C[ci]
        Rt = np.transpose(R_o, (0, 2, 1))
        for _ in range(iters):
            d = self.X[self.obs_pt[osel]] - C_o
            xc = _mv(Rt, d)
            z = np.where(np.abs(xc[:, 2]) < 1e-6, 1e-6, xc[:, 2])
            uvp = np.stack([cam.fx * xc[:, 0] / z + cam.cx, cam.fy * xc[:, 1] / z + cam.cy], 1)
            r = (uvp - self.obs_uv[osel]) / sig[:, None]
            w = _huber_w(np.linalg.norm(r, axis=1), k)
            Jpi = np.zeros((len(osel), 2, 3))
            Jpi[:, 0, 0] = cam.fx / z
            Jpi[:, 0, 2] = -cam.fx * xc[:, 0] / z ** 2
            Jpi[:, 1, 1] = cam.fy / z
            Jpi[:, 1, 2] = -cam.fy * xc[:, 1] / z ** 2
            Jp = (Jpi / sig[:, None, None]) @ Rt
            H = np.zeros((len(pts), 3, 3))
            g = np.zeros((len(pts), 3))
            _acc(H, op, _JtWJ(Jp, w, Jp))
            _acc(g, op, _JtWr(Jp, w, r))
            H += 1e-6 * np.eye(3)[None]
            self.X[pts] -= np.linalg.solve(H, g[:, :, None])[:, :, 0]
        return len(pts)

