"""Mapper process: builds the tree map from the front-end's messages (CPU only, no torch).

Poses and structure are 3D:
- Pose of each capture: 6 DoF (camera centre + rotation). Prior = GPS tag (E, N, altitude) and the drone's DLS attitude
  x the camera's fixed mount (hard-mounted camera with a pitch offset: mount_pitch_deg, mount_roll_deg).
- Pair checks: the front-end only matches XFeat features. Each pair is checked here: matches gated around the
  prediction of the current poses and canopy surface, essential-matrix RANSAC (features3d.verify_pair). A failed pair
  is checked again around an unwindowed 2D similarity (re-verification). Accepted inliers become feature tracks.
- Pose solve: sliding-window bundle adjustment per capture (ba.Problem); loop closures and the final map adjust a
  region (closure_region, final_adjust). Crowns are not in the pose solve.
- Canopy surface from the points (features3d.Surface). Trees are 3D points, triangulated from the crown centroids of
  their interior sightings; crown outlines are projected at their tree's height for linking, overlap tests and outlines.

Per capture message: add the capture, check its consecutive pairs, window adjustment, link its crowns to the
partners' crowns (outlines mapped through the poses at their tree's height and shifted by the pair's own matches; the
2D similarity of a pair only re-verification accepted; or the GPS-window fallback for the previous capture), give each
crown the tree of its best link or a new tree. Cross-line pairs (loop-closure candidates) are checked on arrival and
wait. At the end of each line (line_done) the pending pairs of each line pair go into a trial adjustment; pairs whose
observations then fit are accepted, the region is adjusted and the trees they link are merged. At the end: the last
loop-closure checks (in batches of lines), duplicate merge, final adjustment, overlap removal, fused outlines, outputs.

Every pose the rest of the package reads (outputs, video, evaluation) goes through `cap.pose` and `self.cam`: cap.pose
is a P3, the 2D map pose of a capture (image-centre ground point, image heading, scale) that also carries its index in
the 3D problem, and self.cam a MapCamera whose ground / pixel use the 3D camera and the canopy surface for P3 poses.
"""
import json
import math
import os
import resource
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from . import outputs
from ..core.geometry import Camera, convex_overlap, polygon_area
from .ba import Problem
from .features3d import Surface, Tracks, node_key, verify_pair
from .geom import Cam3, triangulate, triangulate_many

_PAGE = os.sysconf("SC_PAGE_SIZE")


# ---- process memory ---------------------------------------------------------------------------------------------------
def malloc_trim():
    """glibc malloc_trim(0): hand free heap pages back to the OS (all arenas). Cheap next to a capture."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return True
    except (OSError, AttributeError):
        return False


def rss_mb(pid="self"):
    try:
        with open(f"/proc/{pid}/statm") as fh:
            return int(fh.read().split()[1]) * _PAGE / 2 ** 20
    except (OSError, ValueError, IndexError):
        return None


# ---- captures, trees, crown links ------------------------------------------------------------------------------------
class Cap:
    def __init__(self, idx, msg, cam):
        self.idx, self.name, self.t, self.line = idx, msg["name"], msg["t"], msg["line"]
        self.clock = msg.get("clock")  # sunlight sensor's clock (s since boot)
        self.lat, self.lon, self.alt = msg["lat"], msg["lon"], msg["alt"]
        self.yaw, self.pitch, self.roll = msg["yaw"], msg["pitch"], msg["roll"]
        self.gps = np.array([msg["E"], msg["N"]])
        self.H0 = cam.H0(self.alt)
        self.pose = cam.initial_pose(msg["E"], msg["N"], self.yaw)
        self.psi0 = float(self.pose[2])
        self.crowns = msg["crowns"]
        for c in self.crowns:
            c["tree"], c["src"] = None, ""
        self.timing = dict(msg["timing"])
        self.t_release, self.t_frontend_done = msg["t_release"], msg["t_done"]
        self.backlog = msg["backlog"]
        self.mapping = msg.get("mapping", True)  # False: off the transects, localisation only (no crowns)
        self.gate = msg.get("gate")
        self.cross_queued = int(msg.get("cross_queued", 0))  # cross-line pairs queued for it (periodic checks wait)
        self.k3 = None


class Tree:
    __slots__ = ("id", "obs", "pos", "opp")

    def __init__(self, tid):
        self.id, self.obs, self.pos = tid, [], None
        self.opp = set()  # mapped captures whose frame held the tree >= conf_margin_m inside (online count)


class P3(np.ndarray):
    """2D map pose [E, N, psi, s] of a capture that also carries its index in the 3D problem."""

    def __new__(cls, arr, k3):
        obj = np.asarray(arr, float).view(cls)
        obj.k3 = k3
        return obj

    def __array_finalize__(self, obj):
        self.k3 = getattr(obj, "k3", None)


class MapCamera(Camera):
    """The 2D Camera interface (outputs, video, evaluation); for P3 poses ground / pixel go through the 3D camera and
    the canopy surface."""

    def __init__(self, camj, m):
        super().__init__(camj)
        self.m = m

    def ground(self, pose, H0, cols, rows):
        if isinstance(pose, P3) and pose.k3 is not None:
            m = self.m
            uv = np.stack([np.asarray(cols, float).ravel(), np.asarray(rows, float).ravel()], 1)
            return m.cam3.ray_surface(m.prob.C[pose.k3], m.prob.R[pose.k3], uv, m.surface_fn)[:, :2]
        return super().ground(pose, H0, cols, rows)

    def pixel(self, pose, H0, east, north):
        if isinstance(pose, P3) and pose.k3 is not None:
            m = self.m
            E, N = np.atleast_1d(np.asarray(east, float)), np.atleast_1d(np.asarray(north, float))
            X = np.stack([E, N, m.surface_fn(E, N)], 1)
            uv, _ = m.cam3.project(m.prob.C[pose.k3], m.prob.R[pose.k3], X)
            return uv
        return super().pixel(pose, H0, east, north)


def _raster(poly, x0, y0, w, h, s):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round((np.asarray(poly) - [x0, y0]) * s).astype(np.int32)], 1)
    return m.astype(bool)


def link_crowns(cam, ca, cb, mapper, iou_min, interior_only=False, scale=0.5):
    """One-to-one crown links (i in a, j in b, IoU): a's outlines mapped into b's pixels by `mapper`, IoU measured
    inside the area both captures see (so crowns cut by an image edge compare fairly), best first."""
    quad = mapper(cam.corners)
    area, region = convex_overlap(quad, cam.corners)
    if area <= 0 or region is None:
        return []
    rx0, ry0 = region.min(0)
    rx1, ry1 = region.max(0)
    B = [(c["outline"], c["outline"].min(0), c["outline"].max(0)) for c in cb.crowns]
    cand = []
    for i, c in enumerate(ca.crowns):
        if interior_only and c["edge"]:
            continue
        pa = mapper(c["outline"])
        alo, ahi = pa.min(0), pa.max(0)
        if ahi[0] < rx0 or alo[0] > rx1 or ahi[1] < ry0 or alo[1] > ry1:
            continue
        full_a = polygon_area(pa)
        for j, (pb, blo, bhi) in enumerate(B):
            if interior_only and cb.crowns[j]["edge"]:
                continue
            if ahi[0] < blo[0] or alo[0] > bhi[0] or ahi[1] < blo[1] or alo[1] > bhi[1]:
                continue
            x0, y0 = max(min(alo[0], blo[0]), rx0), max(min(alo[1], blo[1]), ry0)
            x1, y1 = min(max(ahi[0], bhi[0]), rx1), min(max(ahi[1], bhi[1]), ry1)
            if x1 <= x0 or y1 <= y0:
                continue
            w, h = int(np.ceil((x1 - x0) * scale)) + 2, int(np.ceil((y1 - y0) * scale)) + 2
            reg = _raster(region, x0, y0, w, h, scale)
            ma = _raster(pa, x0, y0, w, h, scale) & reg
            if ma.sum() < 0.25 * full_a * scale * scale:
                continue
            mb = _raster(pb, x0, y0, w, h, scale) & reg
            inter = int((ma & mb).sum())
            if inter == 0:
                continue
            iou = inter / int((ma | mb).sum())
            if iou >= iou_min:
                cand.append((iou, i, j))
    used_a, used_b, out = set(), set(), []
    for iou, i, j in sorted(cand, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            out.append((i, j, iou))
    return out


def link_crowns_mapped(cam, ca, cb, mapped, iou_min, interior_only=False):
    """link_crowns with each of a's outlines already mapped into b's pixels (mapped[i]; mapped['frame'] maps the frame
    corners)."""
    lut = {id(c["outline"]): mapped[i] for i, c in enumerate(ca.crowns)}

    def mapper(pts):
        r = lut.get(id(pts))
        return r if r is not None else quad(pts)
    quad = mapped["frame"]
    return link_crowns(cam, ca, cb, mapper, iou_min, interior_only)


def sim_mapper(M):
    M = np.asarray(M, float)
    return lambda pts: np.asarray(pts, float).reshape(-1, 2) @ M[:, :2].T + M[:, 2]


def near_pairs(P, R):
    """Pairs of points closer than R, as sorted [(distance, i, j)] with i < j (grid of R cells: O(n) for spread-out
    points instead of the n x n distance matrix; the same pairs, distances and order)."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return []
    key = np.floor(P / R).astype(np.int64)
    cells = {}
    for i, k in enumerate(map(tuple, key)):
        cells.setdefault(k, []).append(i)
    out = []
    for (kx, ky), members in cells.items():
        cand = np.array([j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cells.get((kx + dx, ky + dy), ())])
        mi = np.array(members)
        D = np.linalg.norm(P[mi][:, None] - P[cand][None], axis=-1)
        for a, b in zip(*np.nonzero(D < R)):
            i, j = int(mi[a]), int(cand[b])
            if i < j:
                out.append((float(D[a, b]), i, j))
    out.sort()
    return out


# keys of the mapping settings that are the 3D mapper's (reported in mapper3d.json)
BA_KEYS = ("window", "window_iters", "full_iters", "full_max_pts_per_cap", "surface_every", "obs_sigma", "max_px",
           "max_dh", "sigma_gps", "sigma_alt", "sigma_step", "sigma_step_alt", "sigma_att_deg", "huber")
VERIFY_KEYS = ("gate_cons_px", "gate_cross_px", "gate_top", "ransac_px", "ransac_iters", "ransac_method",
               "min_inliers", "max_rot_err_deg", "max_dir_err_deg", "max_keep", "reverify_top", "reverify_rot_deg",
               "reverify_ransac_px", "sim_min_inliers", "sim_max_scale_err")
CLOSURE_KEYS = ("cross_min_agree", "closure_max_px", "closure_min_obs", "closure_min_pairs", "link_radius_px",
                "link_min_near", "closure_region", "final_adjust", "final_batch_lines", "grid_search")


class Mapper:
    def __init__(self, cfg, paths, out_dir):
        """cfg: the mapping settings at the run's image size (scaled.scale_settings). paths: dict(calib=<folder with
        camera.json>, reference=<folder with test_frames.txt, optional>, flight=<flight folder>)."""
        self.cfg = cfg
        camj = json.loads((Path(paths["calib"]) / "camera.json").read_text())
        self.out = Path(out_dir)
        self.flight_dir = str(paths.get("flight", ""))
        tf = Path(paths.get("reference") or ".") / "test_frames.txt"
        self.test_frames = set(tf.read_text().split()) if tf.exists() else set()
        self.caps, self.by_name, self.by_line = [], {}, {}
        self.trees, self.next_tree = {}, 1
        self.ties, self.cross_pending, self.pair_rows = [], [], []
        self.links_found = self.links_used = 0
        self.zone = None
        self.cross_decisions = []
        self.last_cross = 0
        self.snapshots = []
        self.history = []
        self.outline_merges = 0
        self.closures = []
        self._closures_recorded = 0
        self.final_dedup = {}
        self.dropped = []
        self.quality = {}  # final per-tree confidence (outputs.write_all)
        self.absorbed = []  # unconfident fragments merged into confident trees (online)
        self.line_done_events = []  # line_done messages: when each line's loop closures were decided
        # periodic loop-closure checks every cross_every_s of capture time (maybe_periodic; 0 = line ends only)
        self.pairs_got = {}         # capture -> cross-line pairs received with it as the newer capture
        self.next_check_t = None
        self.check_idx = 0
        self.periodic_events = []
        self.skipped = []
        # 3D
        self.cam3 = Cam3(camj, (None, float(cfg["mount_pitch_deg"]), float(cfg["mount_roll_deg"])))
        self.cam = MapCamera(camj, self)
        self.frame_full = (camj.get("scale") or {}).get("frame_full")  # full-size frame of a run at a smaller size
        self.prob = Problem(self.cam3, dict(sigma_gps=cfg["sigma_gps"], sigma_alt=cfg["sigma_alt"],
                                            sigma_step=cfg["sigma_step"], sigma_step_alt=cfg["sigma_step_alt"],
                                            huber=cfg["huber"], sigma_att=math.radians(cfg["sigma_att_deg"])))
        self.M = {}                # (a, b) -> matches of the pair, for the message being handled
        self.tracks = Tracks()
        self.pt_of = {}            # track root -> point index
        self.pt_caps = {}          # point index -> set of captures that observe it
        self.surf = Surface(self.cam3.z_canopy)
        self.tree_xyz = {}
        self.verify_rows = []
        self.pair_inl = {}         # (a, b) capture indices -> (pa, pb) inlier pixels of a verified pair
        self.pair_sim = {}         # (a, b) -> 2 x 3 similarity a -> b of a pair only the similarity verified
        self.timing3 = dict(verify_ms=[], window_ba_ms=[], full_ba_ms=[], surface_ms=[], trees_ms=[], link_ms=[])
        self.fix_stats = dict(reverify_tried=0, reverify_essential=0, reverify_similarity_only=0, closure_trials=0,
                              closure_pairs_tested=0, closure_pairs_accepted=0, closure_trials_undone=0,
                              matchlink_pairs=0, matchlink_shift_px=[])
        self.live_pose = {}        # capture -> (C, R) right after its own window adjustment
        self.closure_log = []      # one row per loop-closure check that had pending pairs
        self._with_m = []          # cross-line rows still holding their matches
        self._region = None        # captures of the loop-closure check in progress (closure_region 'lines')
        (self.out / "snapshots").mkdir(parents=True, exist_ok=True)

    # ---- geometry --------------------------------------------------------------------------------------------------
    def surface_fn(self, E, N):
        return self.surf(E, N)

    def CR(self, ci):
        k = self.caps[ci].k3
        return self.prob.C[k], self.prob.R[k]

    def pose2d(self, cap):
        """cap.pose from its 3D pose: image-centre ground point, image heading, scale."""
        C, R = self.prob.C[cap.k3], self.prob.R[cap.k3]
        cx, cy = self.cam3.cx, self.cam3.cy
        P = self.cam3.ray_surface(C, R, np.array([[cx, cy], [cx + 100.0, cy]]), self.surface_fn)
        v = P[1, :2] - P[0, :2]
        psi = math.atan2(-v[1], v[0])
        s = float(np.linalg.norm(v)) * self.cam3.fx / (100.0 * cap.H0)
        cap.pose = P3([P[0, 0], P[0, 1], psi, s], cap.k3)

    def crown_height(self, ci, j):
        cr = self.caps[ci].crowns[j]
        tid = cr.get("tree")
        z0 = self.cam3.z_canopy
        if tid in self.tree_xyz:
            return float(np.clip(self.tree_xyz[tid][2], z0 - 15.0, z0 + 25.0))
        C, R = self.CR(ci)
        return float(self.cam3.ray_surface(C, R, np.array([[cr["col"], cr["row"]]]), self.surface_fn)[0, 2])

    def crown_outline_ground(self, ci, j):
        C, R = self.CR(ci)
        return self.cam3.ray_plane(C, R, self.caps[ci].crowns[j]["outline"], self.crown_height(ci, j))[:, :2]

    def crown_ground(self, ci, j):
        cr = self.caps[ci].crowns[j]
        C, R = self.CR(ci)
        return self.cam3.ray_plane(C, R, np.array([[cr["col"], cr["row"]]]), self.crown_height(ci, j))[0, :2]

    def map_crowns(self, ca, cb):
        """Each of a's outlines mapped into b's pixels through the plane at its own height; the frame quad through the
        surface."""
        Ca, Ra = self.CR(ca.idx)
        Cb, Rb = self.CR(cb.idx)
        out = {}
        for i, c in enumerate(ca.crowns):
            P = self.cam3.ray_plane(Ca, Ra, c["outline"], self.crown_height(ca.idx, i))
            out[i], _ = self.cam3.project(Cb, Rb, P)
        out["frame"] = lambda pts: self.cam.map_pixels(ca.pose, ca.H0, cb.pose, cb.H0, pts)
        return out

    # ---- trees -------------------------------------------------------------------------------------------------------
    def new_tree(self):
        t = Tree(self.next_tree)
        self.trees[t.id] = t
        self.next_tree += 1
        return t

    def caps_of(self, t):
        return {ci for ci, _ in t.obs}

    def merge(self, keep, gone):
        """Merge tree `gone` into tree `keep` (their sightings never share a capture)."""
        if keep == gone:
            return False
        a, b = self.trees[keep], self.trees[gone]
        if self.caps_of(a) & self.caps_of(b):
            return False
        na, nb = len(a.obs), len(b.obs)
        if a.pos is not None and b.pos is not None:
            a.pos = (na * a.pos + nb * b.pos) / (na + nb)
        elif a.pos is None:
            a.pos = b.pos
        for ci, j in b.obs:
            self.caps[ci].crowns[j]["tree"] = keep
        a.obs += b.obs
        a.opp |= b.opp
        del self.trees[gone]
        self.tree_xyz.pop(gone, None)
        self.update_trees([keep])
        return True

    def interior_trees(self, cis):
        out = set()
        for ci in cis:
            for cr in self.caps[ci].crowns:
                if not cr["edge"] and cr["tree"] is not None:
                    out.add(cr["tree"])
        return out

    def trees_seen(self, cis):
        return {cr["tree"] for ci in cis for cr in self.caps[ci].crowns if cr["tree"] is not None}

    def update_trees(self, tids=None):
        """Tree positions: triangulated from the crown centroids of >= 2 interior sightings (if the rays meet at >= 2
        deg and near the canopy), else the mean of the sightings' rays on the canopy surface."""
        a = time.perf_counter()
        z0 = self.cam3.z_canopy
        for tid in (list(self.trees) if tids is None else tids):
            t = self.trees.get(tid)
            if t is None:
                continue
            inner = [(ci, j) for ci, j in t.obs if not self.caps[ci].crowns[j]["edge"]]
            use = inner or t.obs
            X = None
            if len(inner) >= 2:
                Cs = np.array([self.CR(ci)[0] for ci, _ in inner])
                Rs = np.array([self.CR(ci)[1] for ci, _ in inner])
                uv = np.array([[self.caps[ci].crowns[j]["col"], self.caps[ci].crowns[j]["row"]] for ci, j in inner])
                Xt, ang = triangulate(Cs, Rs, self.cam3, uv)
                if ang >= 2.0 and abs(Xt[2] - z0) <= 25.0:
                    X = Xt
            if X is None:
                self.tree_xyz.pop(tid, None)
                G = []
                for ci, j in use:
                    cr = self.caps[ci].crowns[j]
                    C, R = self.CR(ci)
                    G.append(self.cam3.ray_surface(C, R, np.array([[cr["col"], cr["row"]]]), self.surface_fn)[0])
                X = np.mean(G, axis=0)
                if len(use) == 1:
                    self.tree_xyz[tid] = X  # one sighting: surface height
            else:
                self.tree_xyz[tid] = X
            t.pos = np.asarray(X[:2], float).copy()
        self.timing3["trees_ms"].append((time.perf_counter() - a) * 1000)

    def count_opportunities(self, cb):
        """Online track management: every tree whose position lies >= conf_margin_m inside this mapped capture's frame
        had a chance to be detected in it."""
        ids = [t.id for t in self.trees.values() if t.pos is not None]
        if not ids:
            return
        P = np.array([self.trees[i].pos for i in ids])
        for k in np.nonzero(outputs.inside_frame(self.cam, cb, P, self.cfg["conf_margin_m"]))[0]:
            self.trees[ids[k]].opp.add(cb.idx)

    def online_confident(self, t):
        """Confidence as known during the flight (no spread test; outputs.tree_quality has the final one)."""
        cfg = self.cfg
        if len(t.obs) < cfg["conf_min_sightings"] or not t.opp:
            return False
        if all(self.caps[ci].crowns[j]["edge"] for ci, j in t.obs):
            return False
        return len(self.caps_of(t) & t.opp) / len(t.opp) >= cfg["conf_min_ratio"]

    def tied_lines(self):
        """Pairs of lines whose captures are directly tied by an accepted pair (the turn between consecutive lines, or
        a loop closure)."""
        out = set()
        for t in self.ties:
            la, lb = self.caps[t["a"]].line, self.caps[t["b"]].line
            if la != lb:
                out |= {(la, lb), (lb, la)}
        return out

    def _ios(self, pu, pc):
        """Share of polygon pu inside polygon pc (UTM, on a vote_cell_m raster)."""
        cell = self.cfg["vote_cell_m"]
        lo, hi = np.minimum(pu.min(0), pc.min(0)), np.maximum(pu.max(0), pc.max(0))
        W, H = (np.ceil((hi - lo) / cell) + 2).astype(int)
        a, b = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        cv2.fillPoly(a, [np.round((pu - lo) / cell).astype(np.int32)], 1)
        cv2.fillPoly(b, [np.round((pc - lo) / cell).astype(np.int32)], 1)
        return float((a & b).sum()) / max(int(a.sum()), 1)

    def absorb_fragments(self, tids=None, trigger=""):
        """Online fragment absorption (absorb, off by default). An unconfident tree U joins a confident tree C when
        >= absorb_ios of U's outline lies inside C's, U and C were never seen in the same capture, and U's lines are
        C's (absorb_lines 'same') or tied to them ('tied'). Returns the number absorbed."""
        cfg = self.cfg
        if not cfg["absorb"]:
            return 0
        conf = [t for t in self.trees.values() if t.pos is not None and self.online_confident(t)]
        cand = [self.trees[i] for i in (list(self.trees) if tids is None else tids) if i in self.trees]
        cand = [t for t in cand if t.pos is not None and not self.online_confident(t)]
        if not conf or not cand:
            return 0
        C = np.array([t.pos for t in conf])
        tied = self.tied_lines()
        polys, n = {}, 0

        def poly(t):
            if t.id not in polys:
                polys[t.id] = outputs.crown_polygon(self, *outputs.representative(self, t))
            return polys[t.id]
        for u in cand:
            if u.id not in self.trees:
                continue
            lu = {self.caps[ci].line for ci, _ in u.obs}
            d = np.linalg.norm(C - u.pos, axis=1)
            for k in np.argsort(d)[:4]:
                if d[k] > cfg["absorb_max_m"]:
                    break
                c = conf[k]
                if c.id not in self.trees or self.caps_of(c) & self.caps_of(u):
                    continue
                lc = {self.caps[ci].line for ci, _ in c.obs}
                if cfg["absorb_lines"] == "same":
                    if not lu <= lc:
                        continue
                elif not all(l in lc or any((l, x) in tied for x in lc) for l in lu):
                    continue
                ios = self._ios(poly(u), poly(c))
                if ios >= cfg["absorb_ios"]:
                    nu = len(u.obs)
                    if self.merge(c.id, u.id):
                        self.absorbed.append(dict(tree=u.id, into=c.id, sightings=nu, at=len(self.caps),
                                                  trigger=trigger, ios=round(ios, 2)))
                        polys.pop(c.id, None)
                        n += 1
                    break
        return n

    # ---- features -> points ----------------------------------------------------------------------------------------
    def verify(self, a, b, kind):
        """3D check of pair (a, b) on its matches; a failed check is repeated around a 2D similarity
        (re-verification). Returns (result, matches) or (None, None) without matches."""
        m = self.M.get((self.caps[a].name, self.caps[b].name))
        if m is None:
            return None, None
        Ca, Ra = self.CR(a)
        Cb, Rb = self.CR(b)
        surf = None if self.surf.fine is None else self.surface_fn
        v = verify_pair(self.cam3, Ca, Ra, Cb, Rb, m, surf, self.cfg, kind)
        self.timing3["verify_ms"].append(v.get("ms", 0.0))
        self.verify_rows.append(dict(a=self.caps[a].name, b=self.caps[b].name, kind=kind, accepted=v["accepted"],
                                     gated=v["gated"], inliers=v["n_inliers"], rot_err=v["rot_err_deg"],
                                     dir_err=v["dir_err_deg"], ms=round(v.get("ms", 0.0), 1)))
        if not v["accepted"]:
            v2 = self.reverify(a, b, m, kind)
            if v2 is not None:
                v = v2
        if v["accepted"]:
            inl = v["inliers"]
            self.pair_inl[(a, b)] = (m["pa"][inl].astype(float), m["pb"][inl].astype(float))
        return v, m

    def reverify(self, a, b, m, kind):
        """An unwindowed 2D similarity RANSAC on the most similar matches re-centres the window; the essential check is
        repeated around the similarity's prediction, checking only the rotation against the prior (loosely). If it
        still fails but the similarity holds, the crowns are linked with the similarity."""
        cfg = self.cfg
        self.fix_stats["reverify_tried"] += 1
        t0 = time.perf_counter()
        top = np.argsort(-m["sim"].astype(np.float32))[:cfg["reverify_top"]]
        if len(top) < 8:
            return None
        M, inl = cv2.estimateAffinePartial2D(m["pa"][top], m["pb"][top], method=cv2.RANSAC,
                                             ransacReprojThreshold=cfg["reverify_ransac_px"], maxIters=2000,
                                             confidence=0.999)
        if M is None:
            return None
        n_sim = int(inl.sum())
        scale = math.hypot(M[0, 0], M[1, 0])
        row = self.verify_rows[-1]
        row.update(stage2=True, sim_inliers=n_sim)
        if n_sim < cfg["sim_min_inliers"] or abs(scale - 1) > cfg["sim_max_scale_err"]:
            self.timing3["verify_ms"][-1] += (time.perf_counter() - t0) * 1000
            return None
        pred = m["pa"].astype(float) @ M[:, :2].T + M[:, 2]
        Ca, Ra = self.CR(a)
        Cb, Rb = self.CR(b)
        v = verify_pair(self.cam3, Ca, Ra, Cb, Rb, m, None,
                        dict(self.cfg, max_dir_err_deg=180.0, max_rot_err_deg=cfg["reverify_rot_deg"]), kind,
                        pred=pred)
        v["stage"] = 2
        if v["accepted"]:
            self.fix_stats["reverify_essential"] += 1
        else:
            self.pair_sim[(a, b)] = M
            self.fix_stats["reverify_similarity_only"] += 1
        row.update(accepted=v["accepted"], stage2_inliers=v["n_inliers"], stage2_rot_err=v["rot_err_deg"],
                   similarity_only=not v["accepted"])
        self.timing3["verify_ms"][-1] += (time.perf_counter() - t0) * 1000
        return v

    def add_points(self, a, b, m, inl):
        """Inlier matches of pair (a, b) -> track observations: new points (two-view triangulation), new sightings of
        existing points, or merged points."""
        if not len(inl):
            return
        cfg = self.cfg
        ka_all = [node_key(self.caps[a].k3, 0, m["ch"][i], m["ia"][i]) for i in inl]
        kb_all = [node_key(self.caps[b].k3, m["k"], m["ch"][i], m["ib"][i]) for i in inl]
        new_i, add_c, add_p, add_uv = [], [], [], []
        T = self.tracks
        for n, i in enumerate(inl):
            ka, kb = ka_all[n], kb_all[n]
            ra = T.root(ka) if ka in T.parent else None
            rb = T.root(kb) if kb in T.parent else None
            pa_, pb_ = self.pt_of.get(ra), self.pt_of.get(rb)
            if pa_ is not None and not self.prob.pt_alive[pa_]:
                pa_ = None  # the track's point was removed: start a new one
            if pb_ is not None and not self.prob.pt_alive[pb_]:
                pb_ = None
            if pa_ is None and pb_ is None:
                new_i.append(n)
                continue
            if pa_ is not None and pb_ is not None:
                if pa_ == pb_ or (self.pt_caps[pa_] & self.pt_caps[pb_]):
                    continue
                self.prob.obs_pt[self.prob.obs_pt == pb_] = pa_
                self.pt_caps[pa_] |= self.pt_caps.pop(pb_)
                self.prob.pt_alive[pb_] = False
                T.union(ra, rb)
                self.pt_of.pop(rb, None)
                self.pt_of[T.root(ka)] = pa_
                continue
            # one side known
            if pa_ is not None:
                p, key, cap, uv, known = pa_, kb, b, m["pb"][i], ka
            else:
                p, key, cap, uv, known = pb_, ka, a, m["pa"][i], kb
            k3 = self.caps[cap].k3
            if k3 in self.pt_caps[p]:
                continue
            T.add(key, k3, uv)
            r0 = T.root(known)
            T.union(r0, key)
            self.pt_of[T.root(known)] = p
            self.pt_caps[p].add(k3)
            add_c.append(k3)
            add_p.append(p)
            add_uv.append(uv)
        if new_i:
            sel = np.array([inl[n] for n in new_i])
            Ca, Ra = self.CR(a)
            Cb, Rb = self.CR(b)
            X, ang = triangulate_many(Ca, Ra, Cb, Rb, self.cam3, m["pa"][sel].astype(float), m["pb"][sel].astype(float))
            ua, za = self.cam3.project(Ca, Ra, X)
            ub, zb = self.cam3.project(Cb, Rb, X)
            ok = ((np.linalg.norm(ua - m["pa"][sel], axis=1) < cfg["max_px"])
                  & (np.linalg.norm(ub - m["pb"][sel], axis=1) < cfg["max_px"]) & (za > 1) & (zb > 1)
                  & (np.abs(X[:, 2] - self.cam3.z_canopy) < cfg["max_dh"]) & (ang > 1.0))
            idx = self.prob.add_points(X[ok]) if ok.any() else []
            ka3, kb3 = self.caps[a].k3, self.caps[b].k3
            for q, n in zip(idx, np.array(new_i)[ok]):
                i = inl[n]
                T.add(ka_all[n], ka3, m["pa"][i])
                T.add(kb_all[n], kb3, m["pb"][i])
                T.union(ka_all[n], kb_all[n])
                self.pt_of[T.root(ka_all[n])] = int(q)
                self.pt_caps[int(q)] = {ka3, kb3}
                add_c += [ka3, kb3]
                add_p += [int(q), int(q)]
                add_uv += [m["pa"][i], m["pb"][i]]
        if add_c:
            self.prob.add_obs(add_c, add_p, np.array(add_uv), cfg["obs_sigma"])

    def clean_obs(self, caps3=None):
        """Drop observations with large residuals (of the given 3D captures, or all) and points far from the canopy."""
        P = self.prob
        sel = np.arange(len(P.obs_cam)) if caps3 is None else np.nonzero(np.isin(P.obs_cam, caps3))[0]
        if not len(sel):
            return 0
        r, z = P.reproj(sel)
        bad = sel[(np.linalg.norm(r, axis=1) > self.cfg["max_px"]) | (z < 1.0)]
        far = np.abs(P.X[:, 2] - self.cam3.z_canopy) > self.cfg["max_dh"]
        P.pt_alive &= ~far
        mask = np.zeros(len(P.obs_cam), bool)
        mask[bad] = True
        mask |= ~P.pt_alive[P.obs_pt]
        for ci, pi in zip(P.obs_cam[mask], P.obs_pt[mask]):
            s = self.pt_caps.get(int(pi))
            if s is not None:
                s.discard(int(ci))
        P.drop_obs(mask)
        cnt = np.bincount(P.obs_pt, minlength=len(P.X))
        lone = P.pt_alive & (cnt < 2)
        P.pt_alive &= ~lone
        if lone.any():
            P.drop_obs(lone[P.obs_pt])
        return int(mask.sum())

    def rebuild_surface(self):
        a = time.perf_counter()
        self.surf = Surface(self.cam3.z_canopy).build(self.prob.X[self.prob.pt_alive])
        self.timing3["surface_ms"].append((time.perf_counter() - a) * 1000)

    # ---- adjustments -------------------------------------------------------------------------------------------------
    def _after_solve(self, cis):
        for ci in cis:
            self.pose2d(self.caps[ci])

    def solve_window(self):
        cis = list(range(max(0, len(self.caps) - self.cfg["window"]), len(self.caps)))
        a = time.perf_counter()
        r = self.prob.solve([self.caps[ci].k3 for ci in cis], self.cfg["window_iters"])
        self.clean_obs([self.caps[ci].k3 for ci in cis])
        self.timing3["window_ba_ms"].append((time.perf_counter() - a) * 1000)
        if len(self.caps) % self.cfg["surface_every"] == 0:
            self.rebuild_surface()
        self._after_solve(cis)
        self.update_trees(self.interior_trees(cis) | {cr["tree"] for ci in cis for cr in self.caps[ci].crowns
                                                     if cr["tree"] is not None})
        return r

    def full_subset(self, cams3=None):
        """Points used by a full adjustment: per capture the full_max_pts_per_cap points with the most sightings (long
        and cross-line tracks first); None = all points. cams3: only these 3D captures' observations (a regional
        adjustment); None = every capture."""
        K = self.cfg["full_max_pts_per_cap"]
        if not K:
            return None
        P = self.prob
        live = P.pt_alive[P.obs_pt]
        if cams3 is not None:
            live = live & np.isin(P.obs_cam, cams3)
        oc, op = P.obs_cam[live], P.obs_pt[live]
        cnt = np.bincount(op, minlength=len(P.X))
        order = np.lexsort((-cnt[op], oc))
        ocs = oc[order]
        starts = np.r_[0, np.nonzero(np.diff(ocs))[0] + 1]
        rank = np.arange(len(ocs)) - np.repeat(starts, np.diff(np.r_[starts, len(ocs)]))
        return np.unique(op[order][rank < K])

    def region_points(self, cams3):
        """Live points observed by the given 3D captures (all live points for None)."""
        P = self.prob
        if cams3 is None:
            return np.nonzero(P.pt_alive)[0]
        pts = np.unique(P.obs_pt[np.isin(P.obs_cam, cams3)])
        return pts[P.pt_alive[pts]]

    def adjust(self, iters=None, cams=None):
        """Adjustment of every capture (cams None), or of the captures cams (capture indices; the others held: a
        regional adjustment, cost bounded by the region, not the flight)."""
        cis = range(len(self.caps)) if cams is None else sorted(set(cams))
        k3 = None if cams is None else [self.caps[ci].k3 for ci in cis]
        a = time.perf_counter()
        sub = self.full_subset(k3)
        others = None if sub is None else np.setdiff1d(self.region_points(k3), sub)
        r = self.prob.solve(range(len(self.prob.C)) if k3 is None else k3, iters or self.cfg["full_iters"],
                            fixed_points=others)
        if others is not None and len(others):
            self.prob.refine_points(others, 2)
            r["points_refined_only"] = int(len(others))
        self.clean_obs(k3)
        self.timing3["full_ba_ms"].append((time.perf_counter() - a) * 1000)
        self.rebuild_surface()
        self._after_solve(cis)
        self.update_trees(None if cams is None else self.trees_seen(cis))
        return r

    def solve_full(self, iters=None, cams=None):
        """A regional adjustment (cams given), or the whole map: one adjustment (final_adjust 'all') or swept over
        blocks of 3 consecutive lines overlapping by one, in flight order, the rest held (final_adjust 'sweep')."""
        if cams is not None or self.cfg["final_adjust"] != "sweep":
            return self.adjust(iters, cams)
        lines = sorted(self.by_line)
        r = dict(iters=0)
        for i in range(0, max(len(lines) - 2, 1), 2):
            r = self.adjust(iters, cams=[ci for l in lines[i:i + 3] for ci in self.by_line[l]])
        return r

    # ---- messages ----------------------------------------------------------------------------------------------------
    def handle(self, msg):
        """One front-end message: a capture (with its consecutive pairs' matches), a cross-line pair (with its
        matches), a line whose pairs have all been sent (line_done), or an off-transect capture skipped (skip). The
        matches are used for this message only; a cross-line pair waiting for its loop-closure decision keeps them
        until it is decided."""
        kind = msg["kind"]
        keys = []
        if kind == "capture":
            pairs = []
            for p in msg["pairs"]:
                p = dict(p)
                m = p.pop("m", None)
                if m is not None:
                    self.M[(p["a"], p["b"])] = m
                    keys.append((p["a"], p["b"]))
                pairs.append(p)
            msg = dict(msg, pairs=pairs)
        elif kind == "pair":
            msg = dict(msg)
            m = msg.pop("m", None)
            if m is not None:
                self.M[(msg["a"], msg["b"])] = m
                keys.append((msg["a"], msg["b"]))
        n0 = len(self.pair_rows)
        if kind == "capture":
            self.add_capture(msg)
        elif kind == "pair":
            self.add_pair(msg)
        elif kind == "line_done":
            self.line_done(msg)
        elif kind == "skip":
            self.skipped.append(dict(name=msg["name"], reason=msg.get("reason")))
        for k in keys:
            self.M.pop(k, None)
        for row in self.pair_rows[n0:]:
            row["accepted"] = bool(row.get("accepted_3d"))
            if "_m" in row:
                self._with_m.append(row)
        if kind == "capture":
            cb = self.caps[-1]
            cb.timing["partners_accepted"] = int(sum(r["accepted"] for r in self.pair_rows[n0:]))
            self.live_pose[cb.name] = (self.prob.C[cb.k3].copy(), self.prob.R[cb.k3].copy())
        self._drop_decided()

    def _drop_decided(self):
        if not self._with_m:
            return
        pending = {id(p) for p in self.cross_pending}
        keep = []
        for row in self._with_m:
            if id(row) in pending:
                keep.append(row)
            else:
                row.pop("_m", None)
                row.pop("_inl", None)
        self._with_m = keep

    def add_capture(self, msg):
        t0 = time.time()
        cfg = self.cfg
        if self.zone is None:
            self.zone = msg["zone"]
        self.by_line.setdefault(msg["line"], []).append(len(self.caps))
        cb = Cap(len(self.caps), msg, self.cam)
        Rp = self.cam3.prior_R(msg["yaw"], msg["pitch"], msg["roll"])
        G = np.array([msg["E"], msg["N"], msg["alt"]], float)
        cb.k3 = self.prob.add_camera(G.copy(), Rp.copy(), Rp, G, msg["t"])
        self.caps.append(cb)
        self.by_name[cb.name] = cb.idx
        self.pose2d(cb)
        tm = {}
        # 3D check of the consecutive pairs -> tracks, then the window adjustment (poses from features only)
        a = time.time()
        acc = {}
        for p in msg["pairs"]:
            ia = self.by_name[p["a"]]
            v, m = self.verify(ia, cb.idx, "consecutive")
            ok = bool(v and v["accepted"])
            acc[p["a"]] = ok
            if ok:
                self.add_points(ia, cb.idx, m, v["inliers"])
                self.ties.append(dict(a=ia, b=cb.idx, kind="consecutive"))
        tm["verify_ms"] = (time.time() - a) * 1000
        a = time.time()
        r = self.solve_window()
        tm["solve_ms"] = (time.time() - a) * 1000
        tm["solve_iters"] = r.get("iters", 0)
        # crown links to the consecutive partners under the adjusted poses
        a = time.time()
        cand = []
        prev_name = self.caps[-2].name if len(self.caps) > 1 else None
        for p in msg["pairs"]:
            ca = self.caps[self.by_name[p["a"]]]
            links, src = self.consecutive_links(ca, cb, bool(acc.get(p["a"])), p["a"] == prev_name)
            self.links_found += len(links)
            for i, j, iou in links:
                cand.append((iou, j, ca.crowns[i]["tree"], src))
            self.pair_rows.append(dict(p, kind="consecutive", link_source=src, crown_links=len(links),
                                       accepted_3d=acc.get(p["a"]),
                                       decision="accepted" if acc.get(p["a"]) else ("fallback" if links else "rejected")))
        tm["links_ms"] = (time.time() - a) * 1000
        # association: best link first, one crown per tree
        a = time.time()
        used_j, used_t = set(), set()
        for iou, j, tid, src in sorted(cand, key=lambda x: -x[0]):
            if tid is None or tid not in self.trees or j in used_j or tid in used_t:
                continue
            used_j.add(j)
            used_t.add(tid)
            cb.crowns[j]["tree"], cb.crowns[j]["src"] = tid, src
            self.trees[tid].obs.append((cb.idx, j))
            self.links_used += 1
        for j, cr in enumerate(cb.crowns):
            if cr["tree"] is None:
                t = self.new_tree()
                cr["tree"] = t.id
                t.obs.append((cb.idx, j))
        self.update_trees({cr["tree"] for cr in cb.crowns})
        tm["assoc_ms"] = (time.time() - a) * 1000
        if cb.mapping:
            self.count_opportunities(cb)
            a = time.time()
            self.absorb_fragments({cr["tree"] for cr in cb.crowns if cr["tree"] is not None}, "capture")
            tm["absorb_ms"] = (time.time() - a) * 1000
        a = time.time()
        if self.maybe_periodic():
            tm["cross_ms"] = tm.get("cross_ms", 0) + (time.time() - a) * 1000
        if cfg["history"]:
            a = time.time()
            self.record_state(cb)
            tm["history_ms"] = (time.time() - a) * 1000
        tm["mapper_ms"] = (time.time() - t0) * 1000
        cb.t_map_done = time.time()
        tm["latency_ms"] = (cb.t_map_done - cb.t_release) * 1000
        cb.timing.update(tm)

    def consecutive_links(self, ca, cb, accepted, is_prev):
        """Crown links of a consecutive pair: through the poses (+ the pair's matches) if the pair was verified; with
        the 2D similarity if only re-verification's similarity held; else the GPS-window fallback for the previous
        capture. Returns (links, source)."""
        if not accepted and (ca.idx, cb.idx) in self.pair_sim:
            return link_crowns(self.cam, ca, cb, sim_mapper(self.pair_sim[(ca.idx, cb.idx)]),
                               self.cfg["link_iou"]), "similarity"
        if accepted or not self.cfg["fallback_min"]:
            return self.links(ca, cb), "3d"
        if is_prev:
            links = self.fallback(ca, cb)
            return links, ("fallback" if links else "")
        return [], ""

    def links(self, ca, cb, interior_only=False):
        """Crown links of a verified pair. Each outline is mapped through the poses at its tree's height, then shifted
        by the median residual (observed minus pose-predicted position in b) of the pair's inliers within
        link_radius_px of the crown (all inliers if fewer than link_min_near are near): keeps the crown-height
        correction, removes the pose error between the two captures."""
        key = (ca.idx, cb.idx)
        t0 = time.perf_counter()
        if key not in self.pair_inl:
            r = link_crowns_mapped(self.cam, ca, cb, self.map_crowns(ca, cb), self.cfg["link_iou"], interior_only)
            self.timing3["link_ms"].append((time.perf_counter() - t0) * 1000)
            return r
        cfg = self.cfg
        pa_i, pb_i = self.pair_inl[key]
        Ca, Ra = self.CR(ca.idx)
        Cb, Rb = self.CR(cb.idx)
        pred, _ = self.cam3.project(Cb, Rb, self.cam3.ray_surface(Ca, Ra, pa_i, self.surface_fn))
        res = pb_i - pred
        g = np.median(res, axis=0) if len(res) >= cfg["link_min_near"] else np.zeros(2)
        mapped = self.map_crowns(ca, cb)
        for i, c in enumerate(ca.crowns):
            near = np.linalg.norm(pa_i - np.array([c["col"], c["row"]]), axis=1) < cfg["link_radius_px"]
            corr = np.median(res[near], axis=0) if near.sum() >= cfg["link_min_near"] else g
            mapped[i] = mapped[i] + corr
        frame = mapped["frame"]
        mapped["frame"] = lambda pts: frame(pts) + g
        r = link_crowns_mapped(self.cam, ca, cb, mapped, cfg["link_iou"], interior_only)
        self.fix_stats["matchlink_pairs"] += 1
        self.fix_stats["matchlink_shift_px"].append(float(np.linalg.norm(g)))
        self.timing3["link_ms"].append((time.perf_counter() - t0) * 1000)
        return r

    def fallback(self, ca, cb):
        """GPS prediction (current poses) + shift search scored by summed IoU of interior crowns."""
        cfg, cam = self.cfg, self.cam
        ia = [c for c in ca.crowns if not c["edge"]]
        ib = np.array([[c["col"], c["row"]] for c in cb.crowns if not c["edge"]])
        if not ia or not len(ib):
            return []
        pred = lambda pts: cam.map_pixels(ca.pose, ca.H0, cb.pose, cb.H0, pts)  # noqa: E731
        pa = pred(np.array([[c["col"], c["row"]] for c in ia]))
        R, st = cfg["fallback_px"], cfg["fallback_step"]
        shifts = [(dx, dy) for dx in range(-R, R + 1, st) for dy in range(-R, R + 1, st)]
        cnt = [int((np.linalg.norm((pa + s)[:, None] - ib[None], axis=2).min(1) < 30).sum()) for s in shifts]
        best = (0.0, [], None)
        for k in np.argsort(cnt)[::-1][:8]:
            s = np.array(shifts[k], float)
            ln = link_crowns(cam, ca, cb, lambda pts, s=s: pred(pts) + s, cfg["link_iou"], interior_only=True)
            score = sum(x[2] for x in ln)
            if score > best[0]:
                best = (score, ln, s)
        if len(best[1]) >= cfg["fallback_min"]:
            return link_crowns(cam, ca, cb, lambda pts: pred(pts) + best[2], cfg["link_iou"])
        return []

    # ---- loop closures -----------------------------------------------------------------------------------------------
    def line_done(self, msg):
        """A line has ended and all its cross-line pairs have arrived: decide its loop closures now."""
        a = time.time()
        self.decide_cross(trigger=f"end of line {msg['line']}")
        self.line_done_events.append(dict(line=msg["line"], at=len(self.caps), t_done=msg.get("t_done"),
                                          ms=round((time.time() - a) * 1000, 1)))

    def maybe_periodic(self):
        """Periodic loop-closure checks every cross_every_s seconds of capture time (0 = off). The check at time T is
        decided once a capture taken at or after T has arrived and every capture taken before T has received all its
        cross-line pairs. Returns the number of checks run."""
        every = self.cfg["cross_every_s"]
        if not every or not self.caps:
            return 0
        if self.next_check_t is None:
            self.next_check_t = self.caps[0].t + every
        n = 0
        while self.caps[-1].t >= self.next_check_t:
            T = self.next_check_t
            while self.check_idx < len(self.caps) and self.caps[self.check_idx].t < T:
                c = self.caps[self.check_idx]
                if self.pairs_got.get(c.name, 0) < c.cross_queued:
                    return n  # pairs of an earlier capture still queued in the front-end
                self.check_idx += 1
            self.decide_cross(trigger=f"periodic ({every:g} s)")
            self.absorb_fragments(None, "periodic")
            self.periodic_events.append(dict(t=round(T - self.caps[0].t, 2), at=len(self.caps),
                                             newest_t=round(self.caps[-1].t - self.caps[0].t, 2)))
            n += 1
            done_t = self.caps[self.check_idx - 1].t if self.check_idx else T
            self.next_check_t = T + every * max(1, int((done_t - T) // every) + 1)
        return n

    def add_pair(self, msg):
        """A cross-line pair: checked in 3D now; if accepted it waits for its line pair's loop-closure decision."""
        self.pairs_got[msg["b"]] = self.pairs_got.get(msg["b"], 0) + 1
        if msg["a"] not in self.by_name or msg["b"] not in self.by_name:
            return
        a, b = self.by_name[msg["a"]], self.by_name[msg["b"]]
        v, m = self.verify(a, b, "cross")
        row = dict(msg, kind="cross", link_source="", crown_links=0, decision="rejected",
                   accepted_3d=bool(v and v["accepted"]))
        self.pair_rows.append(row)
        if v is not None and v["accepted"]:
            row["decision"] = "pending"
            row["_inl"], row["_m"] = v["inliers"], m
            self.cross_pending.append(row)
        self.maybe_periodic()

    def pair_offset(self, p):
        """Relief-corrected ground offset of a cross-line pair's inliers under the current poses (median of a - b)."""
        a, b = self.by_name[p["a"]], self.by_name[p["b"]]
        m, inl = p["_m"], p["_inl"]
        Ca, Ra = self.CR(a)
        Cb, Rb = self.CR(b)
        ga = self.cam3.ray_surface(Ca, Ra, m["pa"][inl].astype(float), self.surface_fn)
        gb = self.cam3.ray_surface(Cb, Rb, m["pb"][inl].astype(float), self.surface_fn)
        return np.median(ga[:, :2] - gb[:, :2], axis=0)

    def closure_caps(self, keys):
        """Captures a loop-closure check adjusts, for the line pairs `keys` being decided. closure_region 'lines': the
        captures of those lines plus the current window (the rest of the map held); 'all': None = every capture."""
        if self.cfg["closure_region"] != "lines":
            return None
        lines = {l for k in keys for l in k}
        caps = {ci for l in lines for ci in self.by_line.get(l, [])}
        caps |= set(range(max(0, len(self.caps) - self.cfg["window"]), len(self.caps)))
        self._region = sorted(caps)
        return self._region

    def save_state(self):
        P, T = self.prob, self.tracks
        return dict(C=P.C.copy(), R=P.R.copy(), X=P.X.copy(), alive=P.pt_alive.copy(), oc=P.obs_cam.copy(),
                    op=P.obs_pt.copy(), ouv=P.obs_uv.copy(), osig=P.obs_sig.copy(), parent=dict(T.parent),
                    uv=dict(T.uv), pt_of=dict(self.pt_of), pt_caps={k: set(v) for k, v in self.pt_caps.items()})

    def load_state(self, s):
        P, T = self.prob, self.tracks
        P.C, P.R, P.X, P.pt_alive = s["C"], s["R"], s["X"], s["alive"]
        P.obs_cam, P.obs_pt, P.obs_uv, P.obs_sig = s["oc"], s["op"], s["ouv"], s["osig"]
        T.parent, T.uv, self.pt_of, self.pt_caps = s["parent"], s["uv"], s["pt_of"], s["pt_caps"]

    def decide_cross(self, final=False, trigger="periodic"):
        """Loop-closure check. With closure_region 'lines', the final check decides the pairs still pending in batches
        of at most final_batch_lines lines, so each adjustment stays regional."""
        if final and self.cfg["closure_region"] == "lines" and self.cross_pending:
            groups = {}
            for p in self.cross_pending:
                key = (self.caps[self.by_name[p["a"]]].line, self.caps[self.by_name[p["b"]]].line)
                groups.setdefault(key, []).append(p)
            batches, cur, lines = [], [], set()
            for key in sorted(groups, key=lambda k: (min(k), max(k))):
                if cur and len(lines | set(key)) > int(self.cfg["final_batch_lines"]):
                    batches.append(cur)
                    cur, lines = [], set()
                cur += groups[key]
                lines |= set(key)
            batches.append(cur)
            for b in batches:
                self.cross_pending = b
                self._decide_logged(True, trigger)
            self.cross_pending = []
            return None
        return self._decide_logged(final, trigger)

    def _decide_logged(self, final, trigger):
        if not self.cross_pending:
            return self._decide(final, trigger)
        a = time.perf_counter()
        nf, nc, npend = len(self.timing3["full_ba_ms"]), len(self.closures), len(self.cross_pending)
        nt = len(self.timing3.get("closure_trial_ms", []))
        self._region = None
        try:
            r = self._decide(final, trigger)
        finally:
            region, self._region = self._region, None
        self.closure_log.append(dict(
            t=time.time(), caps=len(self.caps), trees=len(self.trees), points=int(self.prob.pt_alive.sum()),
            observations=int(len(self.prob.obs_cam)), pending_before=npend, pending_after=len(self.cross_pending),
            closed=len(self.closures) > nc, full_ba_runs=len(self.timing3["full_ba_ms"]) - nf,
            full_ba_ms=round(float(sum(self.timing3["full_ba_ms"][nf:])), 1),
            trial_ms=round(float(sum(self.timing3.get("closure_trial_ms", [])[nt:])), 1),
            region_caps=None if region is None else len(region),
            ms=round((time.perf_counter() - a) * 1000, 1), trigger="final" if final else trigger))
        return r

    def _decide(self, final, trigger):
        """Every pending verified pair of a line pair with >= cross_min_agree pending pairs (any pair at the end of the
        flight) goes into a trial adjustment. A pair is accepted when its observations then reproject within
        closure_max_px (median, >= closure_min_obs observations); a line pair needs >= closure_min_pairs accepted
        pairs. If any candidate is rejected the trial is undone and only the accepted pairs are added."""
        self.last_cross = len(self.caps)
        n_groups = len(self.cross_decisions)
        before = np.array([c.pose[:2] for c in self.caps])
        if not self.cross_pending:
            return
        cfg = self.cfg
        groups = {}
        for p in self.cross_pending:
            ca, cb = self.caps[self.by_name[p["a"]]], self.caps[self.by_name[p["b"]]]
            groups.setdefault((ca.line, cb.line), []).append(p)
        ready = {k: ps for k, ps in groups.items() if final or len(ps) >= cfg["cross_min_agree"]}
        if not ready:
            return
        a0 = time.perf_counter()
        cand = [p for ps in ready.values() for p in ps]
        off = {id(p): self.pair_offset(p) for p in cand}  # ground offset between the passes before closing (report)
        snap = self.save_state()
        P = self.prob
        n_first = len(P.obs_cam)
        ranges = []
        for p in cand:
            n0 = len(P.obs_cam)
            self.add_points(self.by_name[p["a"]], self.by_name[p["b"]], p["_m"], p["_inl"])
            ranges.append((n0, len(P.obs_cam)))
        new_obs = np.arange(n_first, len(P.obs_cam))
        touched = np.unique(P.obs_pt[new_obs]) if len(new_obs) else np.zeros(0, int)
        region = self.closure_caps(list(ready))  # captures adjusted (None = every capture)
        k3 = None if region is None else [self.caps[ci].k3 for ci in region]
        sub = self.full_subset(k3)
        others = None
        if sub is not None:
            sub = np.union1d(sub, touched)
            others = np.setdiff1d(self.region_points(k3), sub)
        P.solve(range(len(P.C)) if k3 is None else k3, cfg["full_iters"], fixed_points=others)
        rpx = np.linalg.norm(P.reproj(new_obs)[0], axis=1) if len(new_obs) else np.zeros(0)
        self.fix_stats["closure_trials"] += 1
        self.fix_stats["closure_pairs_tested"] += len(cand)
        ok = {}
        for p, (n0, n1) in zip(cand, ranges):
            r = rpx[n0 - n_first:n1 - n_first]
            p["trial_median_px"] = round(float(np.median(r)), 2) if len(r) else None
            p["trial_obs"] = int(len(r))
            ok[id(p)] = bool(len(r) >= cfg["closure_min_obs"] and np.median(r) <= cfg["closure_max_px"])
        accepted, still = [], []
        for key, ps in groups.items():
            if key not in ready:
                still += ps
                continue
            good = [p for p in ps if ok[id(p)]]
            if len(good) >= cfg["closure_min_pairs"]:
                for p in ps:
                    p["decision"] = "accepted" if ok[id(p)] else "rejected"
                accepted += good
                med = np.median([off[id(p)] for p in good], axis=0)
                for p in good:
                    p["offset_m"] = round(float(np.linalg.norm(off[id(p)])), 2)
                self.cross_decisions.append(dict(
                    lines=list(key), n=len(ps), agree=len(good), offset_m=[round(float(x), 2) for x in med],
                    at=len(self.caps),
                    trigger="final" if final else trigger, test="trial adjustment",
                    trial_median_px=[p["trial_median_px"] for p in ps],
                    pairs=[[self.by_name[p["a"]], self.by_name[p["b"]]] for p in good]))
            else:
                for p in ps:
                    if final or not ok[id(p)]:
                        p["decision"] = "rejected"
                    else:
                        still.append(p)  # consistent so far: wait for more pairs of this line pair
        self.cross_pending = still
        self.fix_stats["closure_pairs_accepted"] += len(accepted)
        if len(accepted) < len(cand):
            self.fix_stats["closure_trials_undone"] += 1
            self.load_state(snap)
            for p in accepted:
                self.add_points(self.by_name[p["a"]], self.by_name[p["b"]], p["_m"], p["_inl"])
        self.timing3.setdefault("closure_trial_ms", []).append((time.perf_counter() - a0) * 1000)
        if not accepted:
            return
        for p in accepted:
            self.ties.append(dict(a=self.by_name[p["a"]], b=self.by_name[p["b"]], kind="cross"))
        self.solve_full(cams=region)
        self.close_loops(accepted, before, n_groups, final, trigger)

    def close_loops(self, accepted, before, n_groups, final, trigger):
        """After accepted cross-line pairs are in the poses: merge the trees their crowns link, de-duplicate, record."""
        cfg = self.cfg
        merged = 0
        for p in accepted:
            ca, cb = self.caps[self.by_name[p["a"]]], self.caps[self.by_name[p["b"]]]
            links = self.links(ca, cb)
            p["crown_links"], p["link_source"] = len(links), "3d"
            self.links_found += len(links)
            for i, j, _ in links:
                ta, tb = ca.crowns[i]["tree"], cb.crowns[j]["tree"]
                if ta == tb or ta not in self.trees or tb not in self.trees:
                    continue
                A, B = self.trees[ta], self.trees[tb]
                if A.pos is not None and B.pos is not None and np.linalg.norm(A.pos - B.pos) > cfg["cross_merge_m"]:
                    continue
                keep, gone = (ta, tb) if len(A.obs) >= len(B.obs) else (tb, ta)
                if self.merge(keep, gone):
                    merged += 1
                    self.links_used += 1
        merged += self.merge_duplicates()
        dedup = self.remove_overlaps("rep")
        merged += dedup["merged"] + dedup["dropped"]
        absorbed = self.absorb_fragments(None, "loop closure")
        merged += absorbed
        edge_dropped = self.drop_edge_only()
        shift = np.linalg.norm(np.array([c.pose[:2] for c in self.caps]) - before, axis=1)
        self.closures.append(dict(at=len(self.caps), trigger="final" if final else trigger,
                                  groups=self.cross_decisions[n_groups:], merged=merged,
                                  overlaps_merged=dedup["merged"], overlaps_dropped=dedup["dropped"],
                                  fragments_absorbed=absorbed, edge_only_dropped=edge_dropped,
                                  pose_shift_m=dict(median=round(float(np.median(shift)), 2),
                                                    max=round(float(shift.max()), 2))))

    # ---- duplicates and overlaps -------------------------------------------------------------------------------------
    def merge_duplicates(self):
        """Trees closer than merge_m that never share a capture (real crowns are >= 2 m apart in one frame), closest
        pair first, until none is left. grid_search: the pairs found on a grid of merge_m cells (same pairs)."""
        R = float(self.cfg["merge_m"])
        merged = 0
        while True:
            ids = [t for t in self.trees if self.trees[t].pos is not None]
            if len(ids) < 2:
                return merged
            P = np.array([self.trees[t].pos for t in ids])
            if self.cfg["grid_search"]:
                pairs = [(i, j) for _, i, j in near_pairs(P, R)]
            else:
                D = np.linalg.norm(P[:, None] - P[None], axis=-1)
                np.fill_diagonal(D, np.inf)
                pairs = sorted(np.argwhere(np.triu(D < R, 1)).tolist(), key=lambda ij: D[ij[0], ij[1]])
            done = False
            for i, j in pairs:
                a, b = ids[i], ids[j]
                if a not in self.trees or b not in self.trees:
                    continue
                keep, gone = (a, b) if len(self.trees[a].obs) >= len(self.trees[b].obs) else (b, a)
                if self.merge(keep, gone):
                    merged += 1
                    done = True
            if not done:
                return merged

    def confidence(self, t):
        """A tree's confidence: the sum of the detector's scores over its sightings (how often and how surely seen)."""
        return sum(self.caps[ci].crowns[j]["score"] for ci, j in t.obs)

    def overlapping_pairs(self, outline, thr):
        """Pairs of trees whose map outlines overlap with IoU >= thr, most overlapping first: [(iou, a, b)].
        outline 'rep' = the outline of each tree's most central sighting (loop closures), 'fused' = the vote-grid
        outline (end of flight). IoU on a vote_cell_m raster. During a regional loop closure with grid_search, only
        pairs with a tree seen in the region (the rest of the map did not move)."""
        if self._region is not None and self.cfg["grid_search"]:
            return self._overlapping_pairs_region(outline, thr)
        cell = self.cfg["vote_cell_m"]
        polys = {}
        for t in self.trees.values():
            p = (outputs.fused_outline(self, t, cell)[0] if outline == "fused"
                 else outputs.crown_polygon(self, *outputs.representative(self, t)))
            if p is not None and len(p) >= 3:
                polys[t.id] = p
        ids = list(polys)
        if len(ids) < 2:
            return []
        cen = np.array([polys[i].mean(0) for i in ids])
        lo_all = {i: polys[i].min(0) for i in ids}
        hi_all = {i: polys[i].max(0) for i in ids}
        cand = []
        for i in range(len(ids)):
            d = np.linalg.norm(cen[i + 1:] - cen[i], axis=1)
            for k in np.nonzero(d < 8.0)[0]:
                a, b = ids[i], ids[i + 1 + k]
                if (hi_all[a] < lo_all[b]).any() or (hi_all[b] < lo_all[a]).any():
                    continue
                pa, pb = polys[a], polys[b]
                lo, hi = np.minimum(lo_all[a], lo_all[b]), np.maximum(hi_all[a], hi_all[b])
                W, H = (np.ceil((hi - lo) / cell) + 2).astype(int)
                ma, mb = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
                cv2.fillPoly(ma, [np.round((pa - lo) / cell).astype(np.int32)], 1)
                cv2.fillPoly(mb, [np.round((pb - lo) / cell).astype(np.int32)], 1)
                inter = int((ma & mb).sum())
                if inter:
                    iou = inter / int((ma | mb).sum())
                    if iou >= thr:
                        cand.append((iou, a, b))
        return sorted(cand, reverse=True)

    def _overlapping_pairs_region(self, outline, thr):
        cell = self.cfg["vote_cell_m"]
        seed = {t for t in self.trees_seen(self._region) if t in self.trees and self.trees[t].pos is not None}
        if not seed:
            return []
        ids_all = [t for t in self.trees if self.trees[t].pos is not None]
        P = np.array([self.trees[t].pos for t in ids_all])
        S = np.array([self.trees[t].pos for t in seed])
        lo, hi = S.min(0) - 10.0, S.max(0) + 10.0
        near = [t for t, p in zip(ids_all, P) if (p >= lo).all() and (p <= hi).all()]
        polys = {}
        for t in near:
            tr = self.trees[t]
            p = (outputs.fused_outline(self, tr, cell)[0] if outline == "fused"
                 else outputs.crown_polygon(self, *outputs.representative(self, tr)))
            if p is not None and len(p) >= 3:
                polys[t] = p
        ids = list(polys)
        cen = {i: polys[i].mean(0) for i in ids}
        cand = []
        for d, i, j in near_pairs(np.array([cen[i] for i in ids]), 8.0) if len(ids) > 1 else []:
            a, b = ids[i], ids[j]
            if a not in seed and b not in seed:
                continue
            pa, pb = polys[a], polys[b]
            lo2, hi2 = np.minimum(pa.min(0), pb.min(0)), np.maximum(pa.max(0), pb.max(0))
            if (pa.max(0) < pb.min(0)).any() or (pb.max(0) < pa.min(0)).any():
                continue
            W, H = (np.ceil((hi2 - lo2) / cell) + 2).astype(int)
            ma, mb = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
            cv2.fillPoly(ma, [np.round((pa - lo2) / cell).astype(np.int32)], 1)
            cv2.fillPoly(mb, [np.round((pb - lo2) / cell).astype(np.int32)], 1)
            inter = int((ma & mb).sum())
            if inter:
                iou = inter / int((ma | mb).sum())
                if iou >= thr:
                    cand.append((iou, a, b))
        return sorted(cand, reverse=True)

    def drop_tree(self, tid, kept, reason="overlap"):
        """Remove a tree from the map; its crowns stay unassigned (suppressed_crowns.csv)."""
        for ci, j in self.trees[tid].obs:
            cr = self.caps[ci].crowns[j]
            cr["tree"], cr["src"], cr["suppressed_by"], cr["suppressed_reason"] = None, "suppressed", kept, reason
        del self.trees[tid]
        self.dropped.append(dict(tree=tid, kept=kept, at=len(self.caps), reason=reason))
        self.tree_xyz.pop(tid, None)

    def drop_edge_only(self):
        """Loop-closure clean-up: remove unconfident trees whose every sighting is cut by a frame edge, except trees
        seen in the last edge_drop_keep_recent captures (still in view). Returns the number removed."""
        if not self.cfg["closure_drop_edge_only"]:
            return 0
        recent = len(self.caps) - int(self.cfg["edge_drop_keep_recent"])
        gone = [t.id for t in self.trees.values()
                if all(self.caps[ci].crowns[j]["edge"] for ci, j in t.obs)
                and max(ci for ci, _ in t.obs) < recent and not self.online_confident(t)]
        for tid in gone:
            self.drop_tree(tid, None, "edge-only, unconfident (loop closure)")
        return len(gone)

    def remove_overlaps(self, outline="rep"):
        """Overlapping trees (IoU >= dedup_iou) cannot both exist; the one with the higher confidence stays. Never seen
        in the same capture: one tree under two IDs, merged. Detected side by side in one capture: the other tree is
        dropped (its map outline overlaps the kept one only through a pose error, and it is the less certain)."""
        thr = self.cfg["dedup_iou"]
        out = dict(outline=outline, merged=0, dropped=0)
        if not thr:
            return out
        for _ in range(3):  # merges change outlines: look again
            changed = 0
            for iou, a, b in self.overlapping_pairs(outline, thr):
                if a not in self.trees or b not in self.trees:
                    continue
                A, B = self.trees[a], self.trees[b]
                keep, gone = (a, b) if self.confidence(A) >= self.confidence(B) else (b, a)
                if self.caps_of(A) & self.caps_of(B):
                    self.drop_tree(gone, keep)
                    out["dropped"] += 1
                else:
                    self.merge(keep, gone)
                    out["merged"] += 1
                changed += 1
            if not changed:
                break
        return out

    # ---- outputs -----------------------------------------------------------------------------------------------------
    def snapshot(self, name=None):
        name = name or f"map_{len(self.caps):04d}"
        outputs.render_map(self, self.out / "snapshots" / f"{name}.png", current=self.caps[-1].idx)
        outputs.write_snapshot_geojson(self, self.out / "snapshots" / f"{name}.geojson")
        self.snapshots.append(name)

    def _geometry(self, reps):
        """Outlines of the given sightings at their tree's height and every capture's footprint, under the current
        poses (for the video)."""
        polys = {}
        for r in reps:
            r = tuple(int(x) for x in r)
            if r not in polys:
                polys[r] = self.crown_outline_ground(*r)
        feet = {c.idx: self.cam.footprint(c.pose, c.H0) for c in self.caps}
        return polys, feet

    def record_state(self, cb):
        """The map as it is after this capture (history, for the video): every capture's pose and footprint, every
        tree's position, detection count, representative sighting and its outline, and the tree of each crown of this
        capture."""
        ids, rep, nobs, pos, conf, ndvi, pri = [], [], [], [], [], [], []
        for t in self.trees.values():
            ids.append(t.id)
            rep.append(outputs.representative(self, t))
            nobs.append(len(t.obs))
            pos.append(t.pos if t.pos is not None else (np.nan, np.nan))
            ok = self.online_confident(t)
            conf.append(ok)
            h = outputs.tree_health(self, t, self.cfg["min_sun_frac"]) if ok else None
            ndvi.append(h["ndvi"] if h else np.nan)
            pri.append(h["pri"] if h and h["pri"] is not None else np.nan)
        s = dict(idx=cb.idx, poses=np.array([c.pose for c in self.caps]), tree_ids=np.array(ids),
                 rep=np.array(rep, int).reshape(-1, 2), nobs=np.array(nobs), pos=np.array(pos, float),
                 confident=np.array(conf, bool), ndvi=np.array(ndvi, float), pri=np.array(pri, float),
                 absorbed=len(self.absorbed), crown_trees=[cr["tree"] for cr in cb.crowns],
                 closures=self.closures[self._closures_recorded:])
        s["polys3d"], s["feet3d"] = self._geometry(s["rep"])
        self.history.append(s)
        self._closures_recorded = len(self.closures)

    def save_history(self):
        """history.pkl: the per-capture states (history on) or the final map only, plus what is needed to draw them
        without the mapper (video.py, compare-mosaic)."""
        import pickle
        cam = self.cam
        caps = [dict(name=c.name, H0=c.H0, gps=c.gps, line=c.line, t=c.t, mapping=c.mapping, gate=c.gate,
                     outlines=[cr["outline"] for cr in c.crowns], edge=[cr["edge"] for cr in c.crowns])
                for c in self.caps]
        reps = [outputs.representative(self, t) for t in self.trees.values()]
        polys3d, feet3d = self._geometry(reps)
        final = dict(poses=np.array([c.pose for c in self.caps]),
                     trees=[dict(id=t.id, nobs=len(t.obs), pos=t.pos, rep=rep,
                                 outline=outputs.fused_outline(self, t, self.cfg["vote_cell_m"])[0],
                                 confident=self.quality.get(t.id, {}).get("confident", True),
                                 **{k: outputs.tree_health(self, t, self.cfg["min_sun_frac"])[k] for k in ("ndvi", "pri")})
                            for t, rep in zip(self.trees.values(), reps)],
                     crown_trees=[[cr["tree"] for cr in c.crowns] for c in self.caps],
                     closures=self.closures[self._closures_recorded:], absorbed=len(self.absorbed),
                     polys3d=polys3d, feet3d=feet3d)
        camera = dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, frame=[cam.W, cam.H],
                      canopy_plane_alt_m=cam.z_canopy, yaw_offset_deg=cam.yaw_offset, frame_full=self.frame_full)
        with open(self.out / "history.pkl", "wb") as fh:
            pickle.dump(dict(caps=caps, states=self.history, final=final, camera=camera, zone=self.zone,
                             pri=any(cr["pri"] is not None for c in self.caps for cr in c.crowns)), fh)

    def save_poses(self, path):
        """poses.npz: each capture's 6-DoF pose live (after its own window adjustment) and final, and the final points
        (the canopy surface), for drawing the mosaic after the flight."""
        names = [c.name for c in self.caps]
        np.savez(path, names=np.array(names),
                 live_C=np.array([self.live_pose[n][0] for n in names]),
                 live_R=np.array([self.live_pose[n][1] for n in names]),
                 final_C=np.array([self.prob.C[c.k3] for c in self.caps]),
                 final_R=np.array([self.prob.R[c.k3] for c in self.caps]),
                 X=self.prob.X[self.prob.pt_alive], z_canopy=self.cam3.z_canopy,
                 mount_deg=np.array(self.cam3.mount_deg))

    def finish(self):
        """End of the flight: last loop-closure checks, duplicate merge, final adjustment, overlap removal (repeated
        until none is left), outputs (+ mapper3d.json, verify_pairs.json, poses.npz, history.pkl)."""
        a = time.time()
        online = {t: tr.pos.copy() for t, tr in self.trees.items() if tr.pos is not None}
        self.decide_cross(final=True)
        self.merge_duplicates()
        self.absorb_fragments(None, "end of flight")
        r = self.solve_full()
        self.final_dedup = dict(outline="fused", merged=0, dropped=0, rounds=0)
        for _ in range(4):  # removing overlaps and re-adjusting can create new ones: repeat until none are left
            d = self.remove_overlaps("fused")
            self.final_dedup["merged"] += d["merged"]
            self.final_dedup["dropped"] += d["dropped"]
            self.final_dedup["rounds"] += 1
            if not d["merged"] and not d["dropped"]:
                break
            r = self.solve_full(iters=3)
        self.outline_merges = self.final_dedup["merged"] + self.final_dedup["dropped"]
        final_ms = (time.time() - a) * 1000
        shifts = [float(np.linalg.norm(tr.pos - online[t])) for t, tr in self.trees.items()
                  if t in online and tr.pos is not None]
        outputs.write_all(self, dict(final_solve=r, final_ms=round(final_ms, 1), outline_merges=self.outline_merges,
                                     final_overlap_removal=self.final_dedup,
                                     flight_dir=self.flight_dir,
                                     online_vs_final_shift_m=dict(
                                         median=round(float(np.median(shifts)), 3) if shifts else None,
                                         p90=round(float(np.percentile(shifts, 90)), 3) if shifts else None,
                                         trees_compared=len(shifts))))
        self.snapshot("map_final_online_style")
        self.save_history()
        self.save_poses(self.out / "poses.npz")
        t = {k: (dict(n=len(v), median=round(float(np.median(v)), 1), p90=round(float(np.percentile(v, 90)), 1),
                      max=round(float(np.max(v)), 1), total_s=round(float(np.sum(v)) / 1000, 1)) if v else None)
             for k, v in self.timing3.items()}
        st = dict(self.fix_stats)
        sh = st.pop("matchlink_shift_px")
        st["matchlink_shift_px"] = (dict(median=round(float(np.median(sh)), 1), p90=round(float(np.percentile(sh, 90)), 1))
                                    if sh else None)
        rows = self.verify_rows
        info = dict(ba={k: self.cfg[k] for k in BA_KEYS}, verify={k: self.cfg[k] for k in VERIFY_KEYS},
                    closures={k: self.cfg[k] for k in CLOSURE_KEYS}, mount_deg=self.cam3.mount_deg, timing=t,
                    points_alive=int(self.prob.pt_alive.sum()), observations=int(len(self.prob.obs_cam)),
                    consecutive_accepted_3d=sum(1 for r in rows if r["kind"] == "consecutive" and r["accepted"]),
                    consecutive_pairs=sum(1 for r in rows if r["kind"] == "consecutive"),
                    cross_accepted_3d=sum(1 for r in rows if r["kind"] == "cross" and r["accepted"]),
                    cross_pairs=sum(1 for r in rows if r["kind"] == "cross"),
                    tree_heights_above_plane_m=(np.percentile([x[2] - self.cam3.z_canopy for x in self.tree_xyz.values()],
                                                              [10, 50, 90]).round(2).tolist() if self.tree_xyz else None),
                    pair_checks=st)
        (self.out / "mapper3d.json").write_text(json.dumps(info, indent=1, default=str))
        (self.out / "verify_pairs.json").write_text(json.dumps(self.verify_rows))


def run_mapper(s, paths, out_dir, q, threads=2):
    """Process entry point: consume messages until 'END', then finish the map and write the outputs and timings
    (runtime/mapper_events.json: every message sent / taken / done with the queue left behind it; every loop-closure
    check)."""
    cv2.setNumThreads(int(threads))
    out = Path(out_dir)
    (out / "runtime").mkdir(parents=True, exist_ok=True)
    log = open(out / "mapper.log", "w")
    try:
        m = Mapper(s, paths, out)
    except Exception as exc:  # the front-end sees the process end and stops
        log.write(f"ERROR starting the mapper: {exc}\n{traceback.format_exc()}\n")
        log.close()
        raise
    ev = []
    t_start = time.time()
    trim_every = int(s.get("malloc_trim_every") or 0)
    try:
        while True:
            t_wait = time.time()
            msg = q.get()
            t_get = time.time()
            if isinstance(msg, str) and msg == "END":
                break
            try:
                inbox = q.qsize()  # messages sent but not yet taken (Linux)
            except NotImplementedError:
                inbox = None
            c0 = time.process_time()
            a = time.time()
            m.handle(msg)
            if trim_every and msg["kind"] == "capture" and len(m.caps) % trim_every == 0:
                malloc_trim()
            b = time.time()
            e = dict(kind=msg["kind"], t_sent=msg.get("t_sent"), t_wait=t_wait, t_get=t_get, t0=a, t1=b,
                     ms=round((b - a) * 1000, 2), cpu_ms=round((time.process_time() - c0) * 1000, 2), inbox=inbox,
                     caps=len(m.caps), trees=len(m.trees), points=int(m.prob.pt_alive.sum()), rss_mb=rss_mb())
            if msg["kind"] == "capture":
                c = m.caps[-1]
                tm = c.timing
                e.update(name=c.name, line=c.line, mapping=bool(c.mapping), t_release=c.t_release,
                         **{k: round(float(tm[k]), 2) for k in ("verify_ms", "solve_ms", "links_ms", "assoc_ms",
                                                                "absorb_ms", "cross_ms", "history_ms")
                            if tm.get(k) is not None},
                         partners=len(msg["pairs"]), partners_accepted=tm.get("partners_accepted"))
                log.write(f"{c.name} line {c.line} {'crowns ' + str(len(c.crowns)) if c.mapping else 'localisation only'}"
                          f" trees {len(m.trees)} mapper {e['ms']:.0f} ms latency {tm['latency_ms']:.0f} ms inbox {inbox}\n")
            elif msg["kind"] == "pair":
                e.update(name=msg["b"], a=msg["a"], accepted=bool(m.pair_rows[-1].get("accepted")) if m.pair_rows else None)
            elif msg["kind"] == "line_done":
                e.update(line=msg["line"])
                log.write(f"line {msg['line']} done: loop closures decided ({e['ms']:.0f} ms)\n")
            log.flush()
            ev.append(e)
        a = time.time()
        c0 = time.process_time()
        m.finish()
        t_fin = time.time()
        log.write("finished\n")
    except Exception as exc:  # record the failure, then fail the process
        log.write(f"ERROR: {exc}\n{traceback.format_exc()}\n")
        log.close()
        raise
    log.close()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    (out / "runtime" / "mapper_events.json").write_text(json.dumps(dict(
        events=ev, closures=m.closure_log, started=t_start,
        finish=dict(t0=a, t1=t_fin, ms=round((t_fin - a) * 1000, 1), cpu_ms=round((time.process_time() - c0) * 1000, 1)),
        stage_ms={k: [round(float(x), 2) for x in v] for k, v in m.timing3.items()},
        rss_peak_mb=round(usage.ru_maxrss / 1024, 1), cpu_total_s=round(usage.ru_utime + usage.ru_stime, 1),
        threads=int(threads)), default=float))
