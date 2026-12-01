"""Pair verification in 3D, feature tracks, canopy surface (numpy + OpenCV, as on the Jetson).

verify_pair: XFeat matches of a capture pair, gated by where the current 3D poses and the canopy surface predict a's
keypoints in b (relief-aware: parallax of tall crowns is predicted, not left to the gate), then an essential-matrix
RANSAC (5-point; models parallax exactly, unlike the 2D similarity), checked against the prior relative rotation and
baseline direction. Inliers are thinned to an even spread for the bundle adjustment.

Tracks: union-find over keypoint identities (capture, quarter turn, channel, keypoint index); a track seen twice in
one capture is dropped (inconsistent).

Surface: canopy height field from the triangulated points, median per cell, holes filled from a coarser grid, then
the canopy plane.
"""
import math

import cv2
import numpy as np

from .geom import so3_log


def thin(pa, n_max, W, H, gx=8, gy=6):
    """Indices of at most n_max points spread over a gx x gy grid (round robin over cells)."""
    if len(pa) <= n_max:
        return np.arange(len(pa))
    cell = (np.clip((pa[:, 0] / W * gx).astype(int), 0, gx - 1) * gy +
            np.clip((pa[:, 1] / H * gy).astype(int), 0, gy - 1))
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]
    rank = np.arange(len(cs)) - np.repeat(starts, np.diff(np.r_[starts, len(cs)]))
    pick = order[np.argsort(rank, kind="stable")][:n_max]
    return np.sort(pick)


def verify_pair(cam, Ca, Ra, Cb, Rb, m, surf, cfg, kind="consecutive", pred=None):
    """Returns dict(accepted, inliers (indices into m's matches), gated, rot_err_deg, dir_err_deg, ms).
    pred: predicted b-pixels of a's keypoints to gate around (default: the poses + surface prediction)."""
    import time
    t0 = time.perf_counter()
    pa, pb = m["pa"].astype(np.float64), m["pb"].astype(np.float64)
    out = dict(accepted=False, inliers=np.zeros(0, int), matches=len(pa), gated=0, n_inliers=0, rot_err_deg=None,
               dir_err_deg=None)
    if len(pa) < 8:
        return out
    if pred is None:
        P = cam.ray_surface(Ca, Ra, pa, surf) if surf is not None else cam.ray_plane(Ca, Ra, pa, cam.z_canopy)
        pred, z = cam.project(Cb, Rb, P)
        front = z > 1.0
    else:
        front = np.ones(len(pa), bool)
    gate = cfg["gate_cons_px"] if kind == "consecutive" else cfg["gate_cross_px"]
    near = np.nonzero((np.linalg.norm(pred - pb, axis=1) < gate) & front)[0]
    if cfg.get("gate_top") and len(near) > cfg["gate_top"]:
        near = near[np.argsort(-m["sim"][near].astype(np.float32))[:cfg["gate_top"]]]
    out["gated"] = int(len(near))
    if len(near) < max(cfg["min_inliers"], 8):
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
    method = getattr(cv2, cfg.get("ransac_method", "RANSAC"))  # RANSAC | USAC_FAST (~6x faster, the same map)
    E, inl = cv2.findEssentialMat(pa[near], pb[near], cam.K, method=method, prob=0.999,
                                  threshold=cfg["ransac_px"], maxIters=cfg.get("ransac_iters", 2000))
    if E is None or inl is None:
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out
    if E.shape[0] > 3:
        E = E[:3]
    inl = inl.ravel().astype(bool)
    n, Rr, tr, mask = cv2.recoverPose(E, pa[near][inl], pb[near][inl], cam.K)
    # prior relative pose: x_b = R_ba x_a + t, R_ba = Rb^T Ra, t ~ Rb^T (Ca - Cb)
    Rba = Rb.T @ Ra
    tba = Rb.T @ (Ca - Cb)
    rot_err = math.degrees(float(np.linalg.norm(so3_log(Rr @ Rba.T))))
    tb = tba / max(np.linalg.norm(tba), 1e-9)
    dir_err = math.degrees(math.acos(float(np.clip(tr.ravel() @ tb, -1, 1))))
    ok_idx = near[inl][mask.ravel() > 0]
    out.update(n_inliers=int(len(ok_idx)), rot_err_deg=round(rot_err, 2), dir_err_deg=round(dir_err, 1))
    accepted = (len(ok_idx) >= cfg["min_inliers"] and rot_err <= cfg["max_rot_err_deg"]
                and dir_err <= cfg["max_dir_err_deg"])
    if accepted:
        keep = thin(pa[ok_idx], cfg["max_keep"], cam.W, cam.H)
        out["inliers"] = ok_idx[keep]
    out["accepted"] = bool(accepted)
    out["ms"] = (time.perf_counter() - t0) * 1000
    return out


class Tracks:
    """Incremental union-find over keypoint nodes; node key = (capture, turn k, channel, keypoint index)."""

    def __init__(self):
        self.parent = {}
        self.uv = {}       # node -> (capture, u, v)

    def _find(self, a):
        p = self.parent
        root = a
        while p[root] != root:
            root = p[root]
        while p[a] != root:
            p[a], a = root, p[a]
        return root

    def add(self, key, cap, uv):
        if key not in self.parent:
            self.parent[key] = key
            self.uv[key] = (cap, float(uv[0]), float(uv[1]))

    def union(self, a, b):
        ra, rb = self._find(a), self._find(b)
        if ra != rb:
            self.parent[rb] = ra

    def components(self, nodes=None):
        """{root: [(capture, u, v), ...]} over all nodes (or those given)."""
        out = {}
        for n in (self.parent if nodes is None else nodes):
            out.setdefault(self._find(n), []).append(self.uv[n])
        return out

    def root(self, key):
        return self._find(key)


def node_key(cap, k, ch, idx):
    return ((int(cap) * 4 + int(k)) * 3 + int(ch)) * 100000 + int(idx)


class Surface:
    """Canopy height field U(E, N): median of point heights per cell, holes from a coarser grid, else the plane."""

    def __init__(self, z0, cell=1.0, coarse=5.0):
        self.z0, self.cell, self.coarse = z0, cell, coarse
        self.fine = self.crs = None

    def build(self, X):
        X = np.asarray(X, float)
        if len(X) < 10:
            return self
        self.E0, self.N0 = X[:, 0].min() - 20, X[:, 1].min() - 20
        self.fine = self._grid(X, self.cell)
        self.crs = self._grid(X, self.coarse)
        return self

    def _grid(self, X, cell):
        i = ((X[:, 0] - self.E0) / cell).astype(int)
        j = ((X[:, 1] - self.N0) / cell).astype(int)
        nx, ny = i.max() + 2, j.max() + 2
        key = i * ny + j
        order = np.lexsort((X[:, 2], key))
        ks, zs = key[order], X[order, 2]
        starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
        counts = np.diff(np.r_[starts, len(ks)])
        med = zs[starts + counts // 2]
        G = np.full(nx * ny, np.nan)
        G[ks[starts]] = med
        return dict(G=G.reshape(nx, ny), cell=cell, nx=nx, ny=ny)

    def _look(self, g, E, N):
        i = ((E - self.E0) / g["cell"]).astype(int)
        j = ((N - self.N0) / g["cell"]).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < g["nx"]) & (j < g["ny"])
        out = np.full(len(E), np.nan)
        out[ok] = g["G"][i[ok], j[ok]]
        return out

    def __call__(self, E, N):
        E, N = np.atleast_1d(np.asarray(E, float)), np.atleast_1d(np.asarray(N, float))
        if self.fine is None:
            return np.full(len(E), self.z0)
        z = self._look(self.fine, E, N)
        bad = np.isnan(z)
        if bad.any():
            z[bad] = self._look(self.crs, E[bad], N[bad])
        bad = np.isnan(z)
        z[bad] = self.z0
        return z
