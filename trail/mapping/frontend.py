"""Front-end (owns the GPU): per capture, raw bands -> RGB composite -> crowns + health -> XFeat features; queued
XFeat matching of pairs. In three stages (mapping.cpu_worker: prep and post on their own threads; otherwise all three
in turn on one thread):
  prep  (CPU)  parse the raw bands, radiance, downsample to the pipeline's size (mapping.scale), alignment, composite
  main  (GPU)  XFeat features, transect gate and lines, keyframe decision, partners, crown detection (network only);
               queued pair matching whenever no capture is waiting
  post  (CPU)  overlap removal, NDVI / PRI per crown, saving the frame and masks
A capture's message goes to the mapper, in capture order, once its consecutive pairs are matched and its crowns are
done. A cross-line pair is matched only after its newer capture's message has gone, and a line's `line_done` only
after all its captures' messages, so the mapper always knows the captures a message refers to.

Pairs: matching only (match_ids, with keypoint identities); the mapper checks every pair itself (essential-matrix
RANSAC around its 6-DoF poses, features3d.verify_pair).

Lines (line_mode 'reversal', default): one line per pass of a lawnmower mission. A new line starts when the heading
has turned by more than line_reverse_deg (135) from the current pass direction, the pass directions being the
transect bearing T or T + 180 (the first line takes the closer one); or after a pause longer than line_gap_s. The
heading is the DLS yaw (line_heading 'dls'), or the direction of travel over the last motion_captures captures
('track': for flights flown with one camera heading, e.g. 0011). line_mode 'turn': a DLS yaw change > line_yaw_deg
between consecutive captures, a gap > line_gap_s or a transect-gate switch.
Transect gate: captures off the transects (turns, transit, return home) are localisation only: features, pairs, a pose
in the map, no detection.

Partners. Consecutive: the previous 1-2 captures whose GPS footprints overlap the new one by >= min_overlap; their
matching waits in a queue ahead of the cross-line pairs. Cross-line (loop-closure candidates): up to cross_partners
earlier captures of other lines with that overlap, nearest first; also captures of the same line taken more than
cross_same_line_dt earlier (a line revisiting its own ground). When a line has ended and all its cross-line pairs are
matched, a 'line_done' message tells the mapper to decide its loop closures.

Keyframes (mapping.keyframes): a capture is a keyframe when its GPS footprint overlaps the last keyframe's by less than
kf_overlap, or a new line starts. Every capture is matched to its 1-2 previous captures (the pose chain, crown
tracking); only keyframes keep their features after that and only keyframes queue cross-line pairs, with earlier
keyframes. So feature memory grows with the keyframes, and at most kf_ram_max keyframes stay in RAM (least recently
used ones go to disk and are read back when a later pass overlaps them). Cross-line candidates come from a grid of
keyframe footprint centres (the same candidates as scanning every earlier keyframe, at a cost that does not grow with
the flight).
"""
import json
import math
import time
from collections import OrderedDict, deque
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..core.detector import CrownDetector
from ..core.features import XFeatMatcher, rot_k
from ..core.geometry import Camera, convex_overlap, ll_to_utm, polygon_area, utm_zone
from ..core.radiometry import WLS, Aligner, Illumination, Radiometry, RGBComposite, crown_records
from ..core.tiff import CaptureClock, parse_tiff
from .scaled import MIN_AREA_FULL

OWN_STAGES = ("parse", "reflectance", "align", "composite", "xfeat", "detect", "clean", "indices", "candidates")


def now_ms(sync=None):
    if sync is not None:
        sync()
    return time.perf_counter() * 1000


def match_ids(xf, fa, fb):
    """XFeat matching (mutual nearest neighbours, cosine >= min_cossim, pooled over channels, coincident matches
    counted once), keeping each match's channel and keypoint indices (feature tracks).
    Returns dict(pa, pb (n, 2) float32, sim float16, ch uint8, ia, ib int32) or None."""
    torch = xf.torch
    out = []
    with torch.inference_mode():
        for ch, ((ka, da), (kb, db)) in enumerate(zip(fa, fb)):
            if len(ka) < 2 or len(kb) < 2:
                continue
            da, db = da.to(xf.dev).float(), db.to(xf.dev).float()
            sim = da @ db.t()
            best, m12 = sim.max(dim=1)
            m21 = sim.argmax(dim=0)
            i0 = torch.arange(len(m12), device=xf.dev)
            ok = (m21[m12] == i0) & (best > xf.min_cossim)
            i0, i1, s = i0[ok].cpu().numpy(), m12[ok].cpu().numpy(), best[ok].float().cpu().numpy()
            out.append((ka[i0], kb[i1], s, np.full(len(i0), ch, np.uint8), i0.astype(np.int32), i1.astype(np.int32)))
    if not out:
        return None
    pa, pb, s, ch, ia, ib = (np.concatenate(x) for x in zip(*out))
    keys = np.concatenate([pa // 2, pb // 2], 1).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    first.sort()
    return dict(pa=pa[first].astype(np.float32), pb=pb[first].astype(np.float32), sim=s[first].astype(np.float16),
                ch=ch[first], ia=ia[first], ib=ib[first])


class FeatureStore:
    """XFeat features per capture [(keypoints (n, 2) float32, descriptors (n, 64) float16 torch CPU), ...]. All in RAM,
    except keyframes beyond ram_max (least recently used): those are written to folder/<name>.npz and read back on
    use. Non-keyframes are dropped by the front-end once they are no longer needed."""

    def __init__(self, folder, ram_max=0):
        self.folder, self.ram_max = Path(folder), int(ram_max or 0)
        self.ram = OrderedDict()   # least recently used first
        self.on_disk, self.kf = set(), set()
        self.stats = dict(spilled=0, reloaded=0, dropped=0, spill_ms=0.0, reload_ms=0.0, peak_in_ram=0)

    def put(self, name, feats):
        self.ram[name] = feats
        self.ram.move_to_end(name)
        self.stats["peak_in_ram"] = max(self.stats["peak_in_ram"], len(self.ram))

    def mark_keyframe(self, name):
        self.kf.add(name)
        self._evict()

    def get(self, name):
        if name in self.ram:
            self.ram.move_to_end(name)
            return self.ram[name]
        if name not in self.on_disk:
            raise KeyError(f"features of {name} were dropped")
        import torch
        a = time.perf_counter()
        with np.load(self.folder / f"{name}.npz") as z:
            f = [(z[f"k{c}"], torch.from_numpy(z[f"d{c}"].copy())) for c in range(int(z["n"]))]
        self.stats["reloaded"] += 1
        self.stats["reload_ms"] += (time.perf_counter() - a) * 1000
        self.put(name, f)
        self._evict(keep=name)
        return f

    def drop(self, name):
        if self.ram.pop(name, None) is not None:
            self.stats["dropped"] += 1

    def _evict(self, keep=None):
        if not self.ram_max:
            return
        kfs = [n for n in self.ram if n in self.kf and n != keep]
        while len(kfs) + (keep in self.ram and keep in self.kf) > self.ram_max and kfs:
            self._spill(kfs.pop(0))

    def _spill(self, name):
        a = time.perf_counter()
        f = self.ram.pop(name)
        if name not in self.on_disk:
            self.folder.mkdir(parents=True, exist_ok=True)
            arrs = dict(n=np.array(len(f)))
            for c, (kp, desc) in enumerate(f):
                arrs[f"k{c}"], arrs[f"d{c}"] = np.asarray(kp), desc.numpy()
            np.savez(self.folder / f"{name}.npz", **arrs)
            self.on_disk.add(name)
        self.stats["spilled"] += 1
        self.stats["spill_ms"] += (time.perf_counter() - a) * 1000

    def summary(self):
        return dict(self.stats, in_ram=len(self.ram), on_disk=len(self.on_disk),
                    spill_ms=round(self.stats["spill_ms"], 1), reload_ms=round(self.stats["reload_ms"], 1))


class FrontEnd:
    def __init__(self, cfg, paths, out_dir, send, device="cuda"):
        """cfg: the mapping settings at the run's image size. paths: dict(calib=<folder with meta.json, camera.json,
        maps.npz (at the run's size: scaled.scaled_calib)>, model=<model folder>). send: puts a message on the
        mapper's queue."""
        self.cfg, self.send = cfg, send
        self.out = Path(out_dir)
        calib = Path(paths["calib"])
        meta = json.loads((calib / "meta.json").read_text())
        self.band_roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
        self.pri = bool(meta.get("pri", True))  # False when the camera has no 531 / 570 nm pair
        camj = json.loads((calib / "camera.json").read_text())
        self.cam = Camera(camj)
        sc = camj.get("scale")
        self.raw_size = tuple(sc["raw_scaled"]) if sc else None  # downsampled raw band size (W, H); None = full size
        if sc:  # overlap removal's smallest crown: the same ground area at the smaller size
            import trail.core.postprocess as pp
            pp.MIN_AREA = int(round(MIN_AREA_FULL * sc["sx"] * sc["sy"]))
        self.radio = Radiometry()
        self.illum = Illumination(cfg["dls"], cfg["dls_window"], cfg["dls_max_tilt"], meta["dls_median"])
        self.align = Aligner(calib / "maps.npz")
        self.composite = RGBComposite(meta)
        self.det = CrownDetector(paths["model"], cfg["threshold"], cfg["proposals"], device)
        self.xf = XFeatMatcher(cfg["xfeat_topk"], cfg["xfeat_channels"], device, cfg["xfeat_min_cossim"])
        import torch
        self.sync = torch.cuda.synchronize if device.startswith("cuda") else None
        self.caps, self.order = {}, []
        self.turned, self.images = {}, {}
        self.pending = {}
        self.deferred = deque()           # cross-line pairs (a, b), FIFO
        self.cons_q = deque()             # consecutive pairs (a, b), FIFO, before the cross-line ones
        self.cons_pending = {}            # capture -> consecutive pairs still queued
        self.outbox = deque()             # capture messages waiting for their pairs / crowns (in order)
        self.outmsg = {}
        self.crowns_ready = {}
        self.zone = None
        self.prev_yaw = self.prev_t = self.prev_mapping = None
        self.prev_fix = self.track_yaw = None
        self.line = -1
        self.line_dir = None              # current pass direction (deg), line_mode 'reversal'
        self.line_pending = {}            # line -> pairs still queued for its captures
        self.lines_ended, self.lines_done = set(), set()
        self.clock = CaptureClock()       # capture times from the sunlight sensor's millisecond clock (tiff.py)
        self.track_pts = []               # GPS positions of all earlier captures (gate, 'track')
        self.skipped = []
        self.masks = {}
        # keyframes and the feature store
        self.kf_on = bool(cfg["keyframes"])
        self.kf_overlap = float(cfg["kf_overlap"])
        self.store = FeatureStore(self.out / "kf_features", cfg["kf_ram_max"] if self.kf_on else 0)
        self.keyframes, self.kf_set, self.last_kf = [], set(), None
        self.uses = {}                    # capture -> queued pairs that will read its features
        self.grid, self.grid_cell, self.r_max = {}, None, 0.0
        self.circ = {}
        self.overlap_ms, self.overlap_calls = 0.0, 0
        self.tile = {}                    # TEST ONLY (replay.tile): capture name -> (east shift m, time shift s)
        if cfg["save_frames"]:
            (self.out / "frames").mkdir(parents=True, exist_ok=True)

    # ---- prep stage (CPU) ----------------------------------------------------------------------------------------
    def parse(self, blobs):
        """Bands by pipeline role (528 / 570 / 645 / 900 nm). Another camera declares which of its bands fills each role
        in its meta.json ("band_roles", e.g. a standard RedEdge: {"528": 475, "570": 560, "645": 668, "900": 840})."""
        images, metas = {}, {}
        for b in blobs.values():
            img, m = parse_tiff(b)
            images[m.wl], metas[m.wl] = img, m
        roles = {wl: self.band_roles.get(wl, wl) for wl in WLS}
        missing = [src for src in roles.values() if src not in metas]
        if missing:
            raise ValueError(f"bands {missing} nm missing")
        clocks = [metas[s].clock for s in roles.values() if metas[s].clock is not None]
        clock = float(np.mean(clocks)) if clocks else None  # mean over the pipeline's bands (as replay.scan)
        return {r: images[s] for r, s in roles.items()}, {r: metas[s] for r, s in roles.items()}, clock

    def frame(self, images, metas, t):
        """Reflectance -> aligned bands -> RGB composite at the pipeline's size: radiance at full size (per-raw-pixel
        vignetting and row terms), one area downsample per band, then alignment + crop in one remap with the scaled
        tables. Stage times into t."""
        a = now_ms()
        self.illum.update(metas)
        refl = {}
        for wl in WLS:
            E, _ = self.illum.E(wl)
            r = self.radio.radiance(images[wl], metas[wl]) * np.float32(math.pi / E)
            refl[wl] = r if self.raw_size is None else cv2.resize(r, self.raw_size, interpolation=cv2.INTER_AREA)
        b = now_ms()
        al = {wl: self.align(refl[wl], wl) for wl in WLS}
        c = now_ms()
        e = self.composite(al)
        d = now_ms()
        t.update(reflectance=b - a, align=c - b, composite=d - c)
        return al, e

    @staticmethod
    def _shift(m, de, dt):
        dlon = de / (111320.0 * math.cos(math.radians(m.lat)))
        return replace(m, lon=m.lon + dlon, time=m.time + dt, clock=None if m.clock is None else m.clock + dt)

    def prepare(self, item):
        """Prep stage: raw bands -> aligned bands + RGB composite + XFeat channel images (CPU only)."""
        t = dict(read=item["t_read"] * 1000)
        a = now_ms()
        images, metas, clock = self.parse(item["blobs"])
        sh = self.tile.get(item["name"])
        if sh:
            metas = {wl: self._shift(m, *sh) for wl, m in metas.items()}
            clock = None if clock is None else clock + sh[1]
        t["parse"] = now_ms() - a
        al, e = self.frame(images, metas, t)
        return dict(item=item, metas=metas, clock=clock, al=al, e=e, imgs=self.xf.channel_images(e), t=t)

    def warm_up(self, item):
        """One composite (the running sunlight-sensor median sees the first capture once), then the detector, XFeat
        and matching twice (the first calls compile GPU kernels)."""
        p = self.prepare(dict(item, name="__warm_up__", t_read=0.0))
        for _ in range(2):
            self.det.detect(p["e"])
            f = self.xf.extract(p["imgs"], 0)
            match_ids(self.xf, f, f)
        if self.sync:
            self.sync()

    # ---- heading, lines, transect gate ---------------------------------------------------------------------------
    def heading(self, E, N, dls_yaw):
        """Heading in degrees: the sunlight sensor's yaw (cfg heading 'dls'), or the GPS track ('gps_track': bearing from
        the previous capture once it is > 1.5 m away; the DLS yaw until then)."""
        if self.cfg["heading"] != "gps_track":
            return dls_yaw
        if self.prev_fix is not None:
            de, dn = E - self.prev_fix[0], N - self.prev_fix[1]
            if np.hypot(de, dn) > 1.5:
                self.track_yaw = float(np.degrees(np.arctan2(de, dn)))
                self.prev_fix = (E, N)
        else:
            self.prev_fix = (E, N)
        return self.track_yaw if self.track_yaw is not None else dls_yaw

    def line_heading(self, yaw, E, N):
        """Heading for the line rule: the DLS yaw, or ('track') the direction of travel over the last
        motion_captures captures (None while not moving >= min_step_m per capture)."""
        if self.cfg["line_heading"] != "track":
            return yaw
        k = int(self.cfg["motion_captures"])
        if len(self.track_pts) < k:
            return None
        mv = np.array([E, N]) - self.track_pts[-k]
        if np.hypot(*mv) / k < self.cfg["min_step_m"]:
            return None
        return float(np.degrees(np.arctan2(mv[0], mv[1])))

    def line_of(self, t, yaw, mapping=True, E=None, N=None):
        """Line of the new capture (see the module docstring)."""
        cfg = self.cfg

        def ang(a, b):
            return abs((a - b + 180) % 360 - 180)
        gap = self.prev_t is not None and t - self.prev_t > cfg["line_gap_s"]
        if cfg["line_mode"] == "turn":
            turn = self.prev_yaw is not None and ang(yaw, self.prev_yaw) > cfg["line_yaw_deg"]
            switch = self.prev_mapping is not None and mapping != self.prev_mapping
            new = self.prev_t is None or turn or switch or gap
        else:
            new = self.prev_t is None or gap
            h = self.line_heading(yaw, E, N)
            if h is not None:
                T = float(cfg["transect_yaw"])
                if self.line_dir is None or new:
                    self.line_dir = T if ang(h, T) <= 90 else (T + 180) % 360
                elif ang(h, self.line_dir) > cfg["line_reverse_deg"]:
                    new, self.line_dir = True, (self.line_dir + 180) % 360
        if new:
            if self.line >= 0:
                self.lines_ended.add(self.line)
            self.line += 1
        self.prev_yaw, self.prev_t, self.prev_mapping = yaw, t, mapping
        return self.line

    def transect_check(self, dls_yaw, E, N):
        """Is this capture on a transect (mapped) or in transit / a turn / the return home (localisation only)?
        1. Heading: the sunlight sensor's magnetometer yaw within transect_tol_deg of the transect bearing or its
           reverse.
        2. Motion along the transect: the GPS track over the last motion_captures captures (~10 m) within
           motion_tol_deg of the transect axis, and >= min_step_m per capture. Hovering, climbing / descending and
           sideways moves with the transect heading (as on the return home) fail it.
        Returns (mapping, details)."""
        cfg = self.cfg
        if not cfg["transect_gate"]:
            return True, None
        T, k = cfg["transect_yaw"], int(cfg["motion_captures"])

        def axial(b):  # angle between a bearing and the transect axis, 0-90 deg
            return abs((b - T + 90) % 180 - 90)
        g = dict(yaw_off_deg=round(axial(dls_yaw), 1))
        if len(self.track_pts) < k:
            return False, dict(g, reason="motion unknown")
        mv = np.array([E, N]) - self.track_pts[-k]
        step = float(np.hypot(*mv)) / k
        bearing = float(np.degrees(np.arctan2(mv[0], mv[1])))
        g.update(motion="gps", step_m=round(step, 2), motion_off_deg=round(axial(bearing), 1))
        if g["yaw_off_deg"] > cfg["transect_tol_deg"]:
            return False, dict(g, reason="heading off transect")
        if step < cfg["min_step_m"]:
            return False, dict(g, reason="not moving")
        if g["motion_off_deg"] > cfg["motion_tol_deg"]:
            return False, dict(g, reason="moving across the transects")
        return True, dict(g, reason="on transect")

    # ---- partners --------------------------------------------------------------------------------------------------
    def _circ(self, n):
        c = self.circ.get(n)
        if c is None:
            f = np.asarray(self.caps[n]["foot"], float)
            ctr = f.mean(0)
            c = self.circ[n] = (ctr, float(np.linalg.norm(f - ctr, axis=1).max()))
        return c

    def overlap(self, a, b):
        """Share of b's GPS footprint that a's covers (0 without computing it when their circumcircles are apart)."""
        t0 = time.perf_counter()
        (ca, ra), (cb, rb) = self._circ(a), self._circ(b)
        if float(np.hypot(*(ca - cb))) > ra + rb + 1.0:
            v = 0.0
        else:
            area, _ = convex_overlap(self.caps[a]["foot"], self.caps[b]["foot"])
            v = area / polygon_area(self.caps[b]["foot"])
        self.overlap_ms += (time.perf_counter() - t0) * 1000
        self.overlap_calls += 1
        return v

    def _grid_key(self, c):
        return int(math.floor(c[0] / self.grid_cell)), int(math.floor(c[1] / self.grid_cell))

    def _grid_add(self, n):
        c, r = self._circ(n)
        if self.grid_cell is None:
            self.grid_cell = 2.0 * r
        self.r_max = max(self.r_max, r)
        self.grid.setdefault(self._grid_key(c), []).append(n)

    def _grid_candidates(self, n):
        """Earlier keyframes whose footprint can overlap capture n's (centres within the two circumradii)."""
        if self.grid_cell is None:
            return []
        c, r = self._circ(n)
        k = int(math.ceil((r + self.r_max) / self.grid_cell))
        kx, ky = self._grid_key(c)
        return [m for dx in range(-k, k + 1) for dy in range(-k, k + 1) for m in self.grid.get((kx + dx, ky + dy), ())]

    def choose_cross(self, cand):
        """Cross-line partners from the candidates (distance, capture), nearest first. cross_select 'per_line': the
        nearest candidate of each overlapping line first, then the nearest of the rest if slots are left ('nearest',
        the default, gave the better map)."""
        N = self.cfg["cross_partners"]
        if self.cfg["cross_select"] == "nearest":
            return [p for _, p in cand[:N]]
        first, rest, seen = [], [], set()
        for d, p in cand:
            L = self.caps[p]["line"]
            (rest if L in seen else first).append(p)
            seen.add(L)
        return (first + rest)[:N]

    def _use(self, n):
        self.uses[n] = self.uses.get(n, 0) + 1

    def _unuse(self, n):
        self.uses[n] -= 1
        self._maybe_drop(n)

    def _maybe_drop(self, n):
        """A non-keyframe's features go once no queued pair reads them and no later capture can take it as a
        consecutive partner."""
        if n in self.kf_set or self.uses.get(n, 0) > 0 or n in self.order[-self.cfg["consecutive_partners"]:]:
            return
        self.store.drop(n)

    # ---- main stage (GPU) ------------------------------------------------------------------------------------------
    def process(self, p, backlog, t_dequeue):
        """Main stage of one prepared capture. Returns (timing, post job)."""
        cfg, cam = self.cfg, self.cam
        item, t = p["item"], p["t"]
        name, ref = item["name"], p["metas"][900]
        t["queue_wait"] = (p.get("t_prep_start", t_dequeue) - item["t_release"]) * 1000
        t_cap = self.clock(ref.time, p["clock"])
        if self.zone is None:
            self.zone = utm_zone(ref.lon)
        E, N = (float(v) for v in ll_to_utm(ref.lat, ref.lon, self.zone))
        H0 = cam.H0(ref.alt)
        yaw = self.heading(E, N, ref.yaw)
        pose0 = cam.initial_pose(E, N, yaw)
        self.caps[name] = dict(pose0=pose0, H0=H0, t=t_cap, foot=cam.footprint(pose0, H0), idx=len(self.order))
        a = now_ms()
        self.images[name] = p["imgs"]
        self.store.put(name, self.xf.extract(p["imgs"], 0))
        t["xfeat"] = now_ms(self.sync) - a
        mapping, gate = self.transect_check(ref.yaw, E, N)
        line = self.line_of(t_cap, yaw, mapping, E, N)
        self.caps[name]["line"] = line
        self.track_pts.append(pose0[:2].copy())  # after the gate and line checks (they look back from here)
        is_kf = (not self.kf_on or self.last_kf is None or self.caps[self.last_kf]["line"] != line
                 or self.overlap(self.last_kf, name) < self.kf_overlap)
        a = now_ms()
        cons = [prev for prev in reversed(self.order[-cfg["consecutive_partners"]:])
                if self.overlap(prev, name) >= cfg["min_overlap"]]
        for prev in cons:
            self.cons_q.append((prev, name))
            self._use(prev)
            self._use(name)
        self.cons_pending[name] = len(cons)
        self.line_pending[line] = self.line_pending.get(line, 0) + len(cons)
        t["match"] = now_ms() - a
        self.announce_lines()
        inst = None
        if mapping:
            a = now_ms()
            inst = self.det.detect(p["e"])
            t["detect"] = now_ms(self.sync) - a
        a = now_ms()
        if cfg["cross"] and is_kf:  # loop-closure candidates: earlier keyframes overlapping this one
            cand = []
            for prev in self._grid_candidates(name):
                if prev in cons or (self.caps[prev]["line"] == line
                                    and t_cap - self.caps[prev]["t"] < cfg["cross_same_line_dt"]):
                    continue  # same line: only a revisit (> cross_same_line_dt s earlier) is a loop-closure candidate
                if self.overlap(prev, name) >= cfg["min_overlap"]:
                    d_ = np.linalg.norm(self.caps[prev]["foot"].mean(0) - self.caps[name]["foot"].mean(0))
                    cand.append((d_, prev))
            for prev in self.choose_cross(sorted(cand)):
                self.deferred.append((prev, name))
                self.pending[name] = self.pending.get(name, 0) + 1
                self.line_pending[line] = self.line_pending.get(line, 0) + 1
                self._use(prev)
                self._use(name)
        t["candidates"] = now_ms() - a
        if is_kf:
            self.keyframes.append(name)
            self.kf_set.add(name)
            self.last_kf = name
            self._grid_add(name)
            self.store.mark_keyframe(name)
        self.order.append(name)
        if len(self.order) > cfg["consecutive_partners"]:
            self._maybe_drop(self.order[-cfg["consecutive_partners"] - 1])
        t_done = time.time()
        msg = dict(kind="capture", name=name, t=t_cap, t_exif=ref.time, clock=p["clock"], line=line,
                   lat=ref.lat, lon=ref.lon, alt=ref.alt, yaw=yaw, pitch=ref.pitch, roll=ref.roll, E=E, N=N,
                   zone=self.zone, crowns=[], pairs=[], timing=t, t_release=item["t_release"], t_processed=t_done,
                   t_done=t_done, backlog=backlog, mapping=mapping, gate=gate, dls_yaw=ref.yaw,
                   cross_queued=self.pending.get(name, 0), line_done_msgs=True, keyframe=is_kf)
        self.outbox.append(name)
        self.outmsg[name] = msg
        self.crowns_ready[name] = False
        return t, dict(name=name, al=p["al"], inst=inst, e=p["e"])

    # ---- post stage (CPU) ------------------------------------------------------------------------------------------
    def post(self, job):
        """Overlap removal, NDVI / PRI, saving the frame and masks. Touches only its job and self.masks (thread-safe
        next to the main stage)."""
        cfg, t = self.cfg, {}
        recs, scores, kept = [], [], []
        if job["inst"] is not None:
            a = now_ms()
            scores, kept = self.det.clean(job["inst"])
            b = now_ms()
            recs, _ = crown_records(job["al"], scores, kept, cfg["veg_ndvi"], cfg["min_pri_px"], cfg["min_sun_frac"],
                                    pri_on=self.pri)
            t.update(clean=b - a, indices=now_ms() - b)
        a = now_ms()
        if cfg["save_frames"]:
            cv2.imwrite(str(self.out / "frames" / f"{job['name']}.jpg"), job["e"], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if cfg["save_masks"]:
            from pycocotools import mask as mu
            H, W = job["e"].shape[:2]
            rles = []
            for (y0, y1, x0, x1, m), s in zip(kept, scores):
                full = np.zeros((H, W), np.uint8, order="F")
                full[y0:y1, x0:x1] = m
                r = mu.encode(full)
                rles.append(dict(score=round(s, 4), size=r["size"], counts=r["counts"].decode()))
            self.masks[job["name"]] = rles
        t["save"] = now_ms() - a
        return job["name"], recs, t

    def on_posted(self, name, recs, t):
        """Main thread: a capture's crowns are done; its message may go."""
        msg = self.outmsg[name]
        msg["crowns"] = recs
        msg["timing"].update(t)
        self.crowns_ready[name] = True
        self.flush()
        self.announce_lines()

    # ---- messages, queue -------------------------------------------------------------------------------------------
    def flush(self):
        """Send the capture messages whose consecutive pairs are matched and whose crowns are done, in capture order."""
        while self.outbox and not self.cons_pending.get(self.outbox[0]) and self.crowns_ready.get(self.outbox[0]):
            name = self.outbox.popleft()
            msg = self.outmsg.pop(name)
            t = msg["timing"]
            t["critical_ms"] = sum(t.get(k, 0.0) for k in OWN_STAGES)
            t["match"] = sum(p["extract_ms"] + p["match_ms"] for p in msg["pairs"])
            t["partners"] = len(msg["pairs"])
            t["partners_accepted"] = 0  # the mapper decides
            t["frontend_total"] = t["critical_ms"] + t["match"]
            msg["t_done"] = time.time()
            t["registration_wait_ms"] = (msg["t_done"] - msg["t_processed"]) * 1000
            msg["deferred_queue"] = len(self.deferred) + len(self.cons_q)
            self.send(msg)
            self.crowns_ready.pop(name, None)
            self.maybe_release(name)

    def lines_finished(self):
        """Ended lines with no queued pair and every capture message sent, not yet announced."""
        unsent = {self.caps[n]["line"] for n in self.outmsg}
        out = sorted(L for L in self.lines_ended - self.lines_done if not self.line_pending.get(L) and L not in unsent)
        self.lines_done |= set(out)
        return out

    def announce_lines(self):
        for L in self.lines_finished():
            self.send(dict(kind="line_done", line=L, t_done=time.time()))

    def maybe_release(self, name):
        if not self.pending.get(name) and not self.cons_pending.get(name) and name not in self.outmsg:
            self.release(name)

    def release(self, name):
        """Drop what a capture no longer needs (images and turned features; its own features stay for later pairs)."""
        self.images.pop(name, None)
        for key in [k for k in self.turned if k[0] == name]:
            del self.turned[key]

    def queued(self):
        return len(self.cons_q) + len(self.deferred)

    def runnable(self):
        """Queued matching that can run now: a consecutive pair, or the next cross-line pair once its newer capture's
        message has gone (the mapper must know both captures)."""
        return bool(self.cons_q) or bool(self.deferred and self.deferred[0][1] not in self.outmsg)

    def do_queued(self):
        """One queued pair: consecutive ones first (capture order), then cross-line ones."""
        if self.cons_q:
            return self.do_consecutive()
        return self.do_deferred()

    def do_consecutive(self):
        a, b = self.cons_q.popleft()
        r = self.match_pair(a, b, "consecutive")
        self.outmsg[b]["pairs"].append(r)
        self.cons_pending[b] -= 1
        self.line_pending[self.caps[b]["line"]] -= 1
        self.flush()
        self.maybe_release(b)
        self.announce_lines()
        self._unuse(a)
        self._unuse(b)
        return r

    def do_deferred(self):
        a, b = self.deferred.popleft()
        r = self.match_pair(a, b, "cross")
        self.send(dict(r, kind="pair", t_done=time.time(), queue_left=len(self.deferred)))
        self.pending[b] -= 1
        self.maybe_release(b)
        self.line_pending[self.caps[b]["line"]] -= 1
        self.announce_lines()
        self._unuse(a)
        self._unuse(b)
        return r

    # ---- pairs: matching only (the mapper checks them) -------------------------------------------------------------
    def predictor(self, a, b):
        ca, cb = self.caps[a], self.caps[b]
        return lambda pts: self.cam.map_pixels(ca["pose0"], ca["H0"], cb["pose0"], cb["H0"], pts)

    def features(self, name, k):
        """Features of a capture, its image turned by k x 90 deg (XFeat is not rotation invariant: a pair flown in
        opposite directions is matched against b's turned image)."""
        if k == 0:
            return self.store.get(name), 0.0
        if (name, k) not in self.turned:
            a = now_ms()
            self.turned[(name, k)] = self.xf.extract(self.images[name], k)
            return self.turned[(name, k)], now_ms(self.sync) - a
        return self.turned[(name, k)], 0.0

    def match_pair(self, a, b, kind):
        pred = self.predictor(a, b)
        k = 0 if self.xf.rotation_invariant else rot_k(pred, self.cam.cx, self.cam.cy)
        fb, ext = self.features(b, k)
        fa = self.store.get(a)
        t0 = now_ms()
        m = match_ids(self.xf, fa, fb)  # results copied to the CPU: synchronised
        t1 = now_ms()
        if m is not None:
            m.update(kind=kind, k=k)
        # 'accepted' is the mapper's decision, set by the mapper (pairs.csv)
        return dict(a=a, b=b, kind=kind, k=k, matches=0 if m is None else int(len(m["pa"])), inliers=0, accepted=False,
                    extract_ms=round(ext, 1), match_ms=round(t1 - t0, 1), m=m)
