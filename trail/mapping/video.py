"""Live video of a replay run, from its history.pkl and frames/ (python -m trail video).

Left: the capture (RGB composite) with its delineated crowns, each labelled with its tree ID. Right: the tree map as it was
right after that capture. Every tree is drawn with the outline of its most central sighting, at the poses estimated at
that moment (projected at its tree's height under the 6-DoF poses of that moment). Colour (both panels) = the number of captures the tree has been detected in so far; trees not (yet)
confident (mapper.online_confident during the flight, outputs.tree_quality at the end) are drawn in a light version of
that colour. Also shown: the fitted flight path (grey dots: localisation-only captures off the transects), the current
capture's position and footprint, and the trees seen in it (black outline). A run at a smaller image size
(mapping.scale) is shown at the full-size panel (1255 x 922), its frames and crown outlines scaled up, so every video
has the same layout.

Loop closures (cross-line pairs accepted between two flight lines, then a regional adjustment and tree merges) are
announced in a banner on the map for `closure_show` captures, with the capture pairs that closed the loop linked in
magenta; each closure frame is also saved as closure_<capture>.png.

Bottom row: the live health maps, NDVI (left) and PRI (right), at the same moment. A tree is coloured once the mapper
counts it as confident (its health averaged over its sightings so far: NDVI pixel-weighted over interior sightings, PRI
over sunlit foliage of sightings >= min_sun_frac sunlit); unconfident trees are grey outlines. NDVI: one-hue blue ramp
(light = low), scaled to the 2nd-98th percentile of the final confident trees. PRI: diverging around the flight median
(red = below, possible stress; blue = above), because absolute PRI is biased until the 528 / 570 nm calibration is
checked; hatched = confident but no sunlit PRI. In the capture panel, crowns of confident trees carry their tree's
NDVI and PRI.

The video ends on the final map (after the end-of-flight adjustment, fused outlines; no closure banner in the enlarged
layout, ui > 1), held `hold` seconds. The same
final maps are also written as stills: map_final_detections.png, map_final_ndvi.png, map_final_pri.png.
"""
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..core.geometry import Camera

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _palette(vmax):
    ramp = np.linspace(0, 255, vmax).astype(np.uint8).reshape(-1, 1)
    return [tuple(int(v) for v in c[0]) for c in cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS)]


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], float)  # BGR


# NDVI: sequential, one hue (blue ramp, steps 200 -> 700 of the reference palette), light = low
NDVI_STOPS = [_hex(c) for c in ("#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")]
# PRI: diverging, red (below the flight median) <- neutral grey -> blue (above), equal steps per arm
PRI_STOPS = [_hex(c) for c in ("#b8312f", "#e34948", "#f0a5a0", "#f0efec", "#9ec5f4", "#3987e5", "#1c5cab")]
NO_VALUE = (217, 224, 225)   # #e1e0d9 hatch base
UNCONF = (183, 194, 195)      # #c3c2b7 outline of trees not yet confident


def _ramp(stops, x):
    """x in [0, 1] -> BGR tuple along the stops (linear in sRGB)."""
    x = float(np.clip(x, 0, 1)) * (len(stops) - 1)
    i = min(int(x), len(stops) - 2)
    c = stops[i] + (stops[i + 1] - stops[i]) * (x - i)
    return tuple(int(round(v)) for v in c)


def _light(col, keep=0.3):
    return tuple(int(255 - (255 - v) * keep) for v in col)


def _text(img, s, org, scale, colour=(255, 255, 255), thick=1, stroke=(0, 0, 0)):
    cv2.putText(img, s, org, FONT, scale, stroke, thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


class Canvas:
    def __init__(self, extent, width=None, height=None, scale=None):
        (x0, y0), (x1, y1) = extent
        self.x0, self.y1 = x0, y1
        if scale is None:
            scale = min(height / (y1 - y0), width / (x1 - x0))
        self.s = scale
        self.W = width or int(np.ceil((x1 - x0) * scale))
        self.H = height or int(np.ceil((y1 - y0) * scale))
        self.ox = (self.W - (x1 - x0) * scale) / 2
        self.oy = (self.H - (y1 - y0) * scale) / 2

    def px(self, p):
        p = np.asarray(p, float).reshape(-1, 2)
        return np.round(np.column_stack([self.ox + (p[:, 0] - self.x0) * self.s,
                                         self.oy + (self.y1 - p[:, 1]) * self.s])).astype(np.int32)


class Renderer:
    def __init__(self, run, vmax=12, ui=1.0, no_pri_key=True, ui_title=None, ui_labels=None, ui_bar=None):
        self.run = Path(run)
        self.no_pri_key = bool(no_pri_key)  # hatch + key for confident trees without a sunlit PRI
        self.ui = float(ui)  # size of titles, labels, banners, legend and colour bars (1 = the original layout)
        self.short = self.ui > 1.0  # enlarged: short titles and banners so they fit the panels
        # per-element sizes (default: ui): panel titles, crown labels in the capture panel, colour bars and the
        # detection-count legend
        self.ui_title, self.ui_labels, self.ui_bar = (float(ui if v is None else v) for v in (ui_title, ui_labels, ui_bar))
        with open(self.run / "history.pkl", "rb") as fh:
            self.h = pickle.load(fh)
        self.cam = Camera(self.h["camera"])
        self.caps, self.states, self.final = self.h["caps"], self.h["states"], self.h["final"]
        self.flight = self.caps[0]["name"].split("_")[0]
        top = max([t["nobs"] for t in self.final["trees"]] + [1])
        self.vmax = min(vmax, top)
        self.pal = _palette(self.vmax)
        self._polys, self._feet = {}, {}  # 3D outlines / footprints of the state being drawn (mapper.record_state)
        ff = self.final.get("feet3d") or {}
        feet = [ff[k] if k in ff else self.cam.footprint(self.final["poses"][k], c["H0"]) for k, c in enumerate(self.caps)]
        for s in self.states:
            f = (s.get("feet3d") or {}).get(s["idx"])
            feet.append(f if f is not None else self.cam.footprint(s["poses"][s["idx"]], self.caps[s["idx"]]["H0"]))
        allp = np.concatenate(feet)
        self.extent = (allp.min(0) - 4, allp.max(0) + 4)
        self.fw, self.fh = self.cam.W, self.cam.H
        full = self.h["camera"].get("frame_full")  # a run at a smaller size: shown at the full-size panel
        self.dx = self.dy = 1.0
        if full:
            self.dx, self.dy = full[0] / self.fw, full[1] / self.fh
            self.fw, self.fh = int(full[0]), int(full[1])
        # health colour scales from the final confident trees
        fin = [t for t in self.final["trees"] if t.get("confident", True)]
        nd = np.array([t["ndvi"] for t in fin if t.get("ndvi") is not None], float)
        pr = np.array([t["pri"] for t in fin if t.get("pri") is not None], float)
        self.ndvi_lo, self.ndvi_hi = ((float(np.percentile(nd, 2)), float(np.percentile(nd, 98))) if len(nd) > 1
                                      else (0.3, 0.9))
        if self.ndvi_hi - self.ndvi_lo < 0.02:
            self.ndvi_lo, self.ndvi_hi = self.ndvi_lo - 0.01, self.ndvi_hi + 0.01
        self.pri_on = bool(self.h.get("pri", True)) and len(pr) > 0
        self.pri_mid = float(np.median(pr)) if len(pr) else 0.0
        self.pri_half = (max(abs(np.percentile(pr, 2) - self.pri_mid), abs(np.percentile(pr, 98) - self.pri_mid), 0.002)
                         if len(pr) > 1 else 0.01)

    def _u(self, v):
        return int(round(v * self.ui))

    def _th(self, t):
        return max(1, int(round(t * self.ui)))

    def _title(self, img, title, width):
        t = self.ui_title
        cv2.rectangle(img, (0, 0), (width, int(round(44 * t))), (0, 0, 0), -1)
        cv2.putText(img, title, (int(round(12 * t)), int(round(31 * t))), FONT, 0.8 * t, (255, 255, 255),
                    max(1, int(round(2 * t))), cv2.LINE_AA)

    def _scalebar(self, img, cv):
        L = 10 * cv.s
        y = cv.H - self._u(22)
        cv2.line(img, (20, y), (int(20 + L), y), (0, 0, 0), self._th(3))
        cv2.putText(img, "10 m", (int(20 + L) + self._u(8), y + self._u(5)), FONT, 0.55 * self.ui, (0, 0, 0), self._th(1),
                    cv2.LINE_AA)

    def ndvi_colour(self, v):
        return _ramp(NDVI_STOPS, (v - self.ndvi_lo) / (self.ndvi_hi - self.ndvi_lo))

    def pri_colour(self, v):
        return _ramp(PRI_STOPS, 0.5 + 0.5 * (v - self.pri_mid) / self.pri_half)

    def colour(self, n, confident=True):
        c = self.pal[min(int(n), self.vmax) - 1]
        return c if confident else _light(c)

    def _use(self, geom):
        self._polys, self._feet = geom.get("polys3d") or {}, geom.get("feet3d") or {}

    def poly(self, poses, ci, j):
        p = self._polys.get((int(ci), int(j)))
        if p is not None:
            return p
        c = self.caps[ci]
        return self.cam.ground_pts(poses[ci], c["H0"], c["outlines"][j])

    def foot(self, poses, ci):
        f = self._feet.get(ci)
        return f if f is not None else self.foot(poses, ci)

    def outlines(self, c):
        """A capture's crown outlines in panel pixels."""
        if (self.dx, self.dy) == (1.0, 1.0):
            return c["outlines"]
        return [np.column_stack([(o[:, 0] + 0.5) * self.dx - 0.5, (o[:, 1] + 0.5) * self.dy - 0.5])
                for o in c["outlines"]]

    # ---- panels ---------------------------------------------------------------------------------------------------------
    def capture_panel(self, k, crown_trees, nobs_of, title, conf_of=None, health_of=None):
        c = self.caps[k]
        p = self.run / "frames" / f"{c['name']}.jpg"
        img = cv2.imread(str(p)) if p.exists() else np.full((self.fh, self.fw, 3), 90, np.uint8)
        if img.shape[:2] != (self.fh, self.fw):
            img = cv2.resize(img, (self.fw, self.fh), interpolation=cv2.INTER_CUBIC)
        outlines = self.outlines(c)
        layer = img.copy()
        GREY = (170, 170, 170)  # crowns of trees removed from the map (overlaps, edge-only clean-up)
        conf_of = conf_of or {}
        for out, tid in zip(outlines, crown_trees):
            col = GREY if tid is None else self.colour(nobs_of.get(tid, 1), conf_of.get(tid, True))
            cv2.fillPoly(layer, [np.round(out).astype(np.int32)], col, cv2.LINE_AA)
        img = cv2.addWeighted(layer, 0.35, img, 0.65, 0)
        for out, tid, edge in zip(outlines, crown_trees, c["edge"]):
            col = GREY if tid is None else self.colour(nobs_of.get(tid, 1), conf_of.get(tid, True))
            cv2.polylines(img, [np.round(out).astype(np.int32)], True, col, 2 if edge else 3, cv2.LINE_AA)
        health_of = health_of or {}
        for out, tid in zip(outlines, crown_trees):
            if tid is None:
                continue
            m = out.mean(0)
            u = self.ui_labels
            lth = lambda t: max(1, int(round(t * u)))  # noqa: E731
            lines = [(str(tid), 0.8 * u, lth(2))]
            hv = health_of.get(tid) if conf_of.get(tid, False) else None
            if hv is not None:  # confident: the tree's NDVI / PRI so far
                if np.isfinite(hv[0]):
                    lines.append((f"NDVI {hv[0]:.2f}", 0.55 * u, lth(1)))
                if self.pri_on:
                    lines.append((f"PRI {hv[1]:+.3f}" if np.isfinite(hv[1]) else "PRI -", 0.55 * u, lth(1)))
            sizes = [cv2.getTextSize(t, FONT, sc, th)[0] for t, sc, th in lines]
            y = m[1] - (sum(h for _, h in sizes) + 8 * u * (len(lines) - 1)) / 2
            for (t, sc, th), (tw, h) in zip(lines, sizes):
                y += h
                _text(img, t, (int(m[0] - tw / 2), int(y)), sc, thick=th)
                y += 8 * u
        self._title(img, title, self.fw)
        return img

    def closure_overlay(self, img, cv, poses, closures, banner=True):
        """Loop closures: magenta links between the capture pairs that closed the loop, and a banner (if banner)."""
        MAG = (200, 40, 200)
        lines = []
        for ev in closures:
            for g in ev["groups"]:
                for a, b in g["pairs"]:
                    if a < len(poses) and b < len(poses):
                        pa, pb = cv.px(poses[a, :2])[0], cv.px(poses[b, :2])[0]
                        cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), MAG, 3, cv2.LINE_AA)
                        for p in (pa, pb):
                            cv2.circle(img, (int(p[0]), int(p[1])), 6, MAG, -1, cv2.LINE_AA)
            head = (f"LOOP CLOSURE ({ev['trigger']}): {ev['merged']} trees merged"
                    + (f" (overlaps: {ev.get('overlaps_merged', 0)} merged, {ev.get('overlaps_dropped', 0)} dropped)"
                       if 'overlaps_merged' in ev else "")
                    + (f", {ev['edge_only_dropped']} edge-only trees removed" if ev.get("edge_only_dropped") else "")
                    + f", captures moved by up to {ev['pose_shift_m']['max']:.1f} m")
            if self.short:  # enlarged layout: the headline only, in a larger font
                lines.append(f"LOOP CLOSURE: {ev['merged']} trees merged")
                continue
            lines.append(head)
            for g in ev["groups"][:3]:
                lines.append(f"  line {g['lines'][0]} <-> line {g['lines'][1]}: {g['agree']} of {g['n']} registrations "
                             f"agree, passes {float(np.hypot(*g['offset_m'])):.1f} m apart")
            if len(ev["groups"]) > 3:
                lines.append(f"  ... and {len(ev['groups']) - 3} more pairs of lines")
        if not lines or not banner:
            return
        lines = lines[:7]
        k = 1.6 if self.short else 1.0  # banner font size relative to the original layout
        lh = self._u(26 * k)
        h = lh * len(lines) + self._u(14 * k)
        y0 = img.shape[0] - self._u(50) - h
        over = img.copy()
        cv2.rectangle(over, (10, y0), (img.shape[1] - 10, y0 + h), (255, 235, 255), -1)
        img[:] = cv2.addWeighted(over, 0.85, img, 0.15, 0)
        cv2.rectangle(img, (10, y0), (img.shape[1] - 10, y0 + h), MAG, 2)
        for i, s in enumerate(lines):
            cv2.putText(img, s, (22, y0 + self._u(28 * k) + lh * i), FONT,
                        (0.6 if i == 0 or not s.startswith("  ") else 0.55) * self.ui * k,
                        MAG if not s.startswith("  ") else (60, 0, 60),
                        self._th((2 if not s.startswith("  ") else 1) * k), cv2.LINE_AA)

    def map_panel(self, poses, trees, path_upto, current, seen, title, fused=False, cv=None, closures=(),
                  banner=True):
        if cv is None:
            (x0, y0), (x1, y1) = self.extent
            aspect = (x1 - x0) / (y1 - y0)
            cv = Canvas(self.extent, width=int(self.fh * float(np.clip(aspect, 0.8, 1.8))), height=self.fh)
        img = np.full((cv.H, cv.W, 3), 255, np.uint8)
        for ci in range(path_upto + 1):
            cv2.polylines(img, [cv.px(self.foot(poses, ci))], True, (232, 232, 232), 1,
                          cv2.LINE_AA)
        layer = img.copy()
        polys = []
        for t in trees:
            poly = t["outline"] if fused and t.get("outline") is not None else self.poly(poses, *t["rep"])
            polys.append(poly)
            cv2.fillPoly(layer, [cv.px(poly)], self.colour(t["nobs"], t.get("confident", True)), cv2.LINE_AA)
        img = cv2.addWeighted(layer, 0.75, img, 0.25, 0)
        for t, poly in zip(trees, polys):
            hit = t["id"] in seen
            edge = (0, 0, 0) if hit else ((90, 90, 90) if t.get("confident", True) else (185, 185, 185))
            cv2.polylines(img, [cv.px(poly)], True, edge, 2 if hit else 1, cv2.LINE_AA)
        fs = 0.32 if cv.s < 7 else 0.4
        for t in trees:
            if t["pos"] is not None and np.all(np.isfinite(t["pos"])):
                u, v = cv.px(t["pos"])[0]
                s = str(t["id"])
                (tw, th), _ = cv2.getTextSize(s, FONT, fs, 1)
                cv2.putText(img, s, (int(u - tw / 2), int(v + th / 2)), FONT, fs, (20, 20, 20), 1, cv2.LINE_AA)
        path = cv.px(poses[:path_upto + 1, :2])
        cv2.polylines(img, [path], False, (200, 110, 20), 2, cv2.LINE_AA)
        for k_, (u, v) in enumerate(path):
            on = self.caps[k_].get("mapping", True)
            cv2.circle(img, (int(u), int(v)), 3, (200, 110, 20) if on else (150, 150, 150), -1, cv2.LINE_AA)
        if current is not None:
            cv2.polylines(img, [cv.px(self.foot(poses, current))], True,
                          (40, 40, 230), 2, cv2.LINE_AA)
            u, v = path[current]
            cv2.circle(img, (int(u), int(v)), 7, (40, 40, 230), -1, cv2.LINE_AA)
        self._legend(img)
        self.closure_overlay(img, cv, poses, closures, banner)
        self._scalebar(img, cv)
        self._title(img, title, cv.W)
        return img

    def health_panel(self, kind, poses, trees, path_upto, current, title, cv, fused=False):
        """NDVI (kind 'ndvi') or PRI ('pri') of the confident trees; unconfident trees as grey outlines."""
        img = np.full((cv.H, cv.W, 3), 255, np.uint8)
        for ci in range(path_upto + 1):
            cv2.polylines(img, [cv.px(self.foot(poses, ci))], True, (236, 236, 236), 1,
                          cv2.LINE_AA)
        if kind == "pri" and not self.pri_on:
            msg = "PRI not available: this camera has no 531 / 570 nm band pair"
            (tw, th), _ = cv2.getTextSize(msg, FONT, 0.8 * self.ui, self._th(2))
            cv2.putText(img, msg, ((cv.W - tw) // 2, cv.H // 2), FONT, 0.8 * self.ui, (82, 81, 78), self._th(2), cv2.LINE_AA)
        else:
            layer = img.copy()
            hatch = np.zeros(img.shape[:2], np.uint8)
            drawn = []
            for t in trees:
                poly = t["outline"] if fused and t.get("outline") is not None else self.poly(poses, *t["rep"])
                pp = cv.px(poly)
                if not t.get("confident", False):
                    drawn.append((pp, UNCONF, 1))
                    continue
                v = t.get(kind)
                if v is None or not np.isfinite(v):
                    cv2.fillPoly(layer, [pp], NO_VALUE, cv2.LINE_AA)
                    cv2.fillPoly(hatch, [pp], 1)
                else:
                    cv2.fillPoly(layer, [pp], self.ndvi_colour(v) if kind == "ndvi" else self.pri_colour(v), cv2.LINE_AA)
                drawn.append((pp, (82, 81, 78), 1))
            img = cv2.addWeighted(layer, 0.9, img, 0.1, 0)
            if self.no_pri_key and hatch.any():  # diagonal hatch: confident, no sunlit PRI
                yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
                img[(hatch > 0) & ((xx + yy) % 10 < 2)] = (137, 135, 129)
            for pp, col, th in drawn:
                cv2.polylines(img, [pp], True, col, th, cv2.LINE_AA)
        path = cv.px(poses[:path_upto + 1, :2])
        cv2.polylines(img, [path], False, (195, 194, 183), 1, cv2.LINE_AA)
        if current is not None:
            cv2.polylines(img, [cv.px(self.foot(poses, current))], True,
                          (40, 40, 230), 2, cv2.LINE_AA)
        if kind == "ndvi" or self.pri_on:
            self._colourbar(img, kind)
        self._scalebar(img, cv)
        self._title(img, title, cv.W)
        return img

    def _colourbar(self, img, kind):
        u = self.ui_bar
        U = lambda v: int(round(v * u))  # noqa: E731
        W, h = U(300), U(16)
        x, y = img.shape[1] - W - U(30), int(round(44 * self.ui_title)) + U(18)
        bottom = U(104) if (kind == "pri" and self.no_pri_key) else U(84)
        cv2.rectangle(img, (x - U(12), y - U(10)), (img.shape[1] - U(14), y + bottom), (255, 255, 255), -1)
        if kind == "ndvi":
            title, lo, mid, hi = "tree NDVI", self.ndvi_lo, (self.ndvi_lo + self.ndvi_hi) / 2, self.ndvi_hi
            fmt, col = "{:.2f}", self.ndvi_colour
        else:
            title = "tree PRI (red: below flight median)"
            lo, mid, hi = self.pri_mid - self.pri_half, self.pri_mid, self.pri_mid + self.pri_half
            fmt, col = "{:+.3f}", self.pri_colour
        th = max(1, int(round(u)))
        cv2.putText(img, title, (x, y + U(4)), FONT, 0.45 * u, (11, 11, 11), th, cv2.LINE_AA)
        for i in range(W):
            cv2.line(img, (x + i, y + U(12)), (x + i, y + U(12) + h), col(lo + (hi - lo) * i / (W - 1)), 1)
        for frac, v in ((0, lo), (0.5, mid), (1, hi)):
            s = fmt.format(v)
            (tw, _), _ = cv2.getTextSize(s, FONT, 0.42 * u, th)
            cv2.putText(img, s, (int(x + frac * (W - 1) - tw * frac), y + U(12) + h + U(16)), FONT, 0.42 * u, (82, 81, 78),
                        th, cv2.LINE_AA)
        sq = U(18)
        cv2.polylines(img, [np.array([[x, y + U(62)], [x + sq, y + U(62)], [x + sq, y + U(74)], [x, y + U(74)]])], True,
                      UNCONF, th)
        cv2.putText(img, "not yet confident", (x + U(26), y + U(73)), FONT, 0.42 * u, (82, 81, 78), th, cv2.LINE_AA)
        if kind == "pri" and self.no_pri_key:
            sw = img[y + U(82):y + U(94), x:x + sq]
            sw[:] = NO_VALUE
            yy, xx = np.mgrid[0:sw.shape[0], 0:sw.shape[1]]
            sw[(xx + yy) % 10 < 2] = (137, 135, 129)
            cv2.putText(img, "confident, no sunlit PRI", (x + U(26), y + U(93)), FONT, 0.42 * u, (82, 81, 78), th,
                        cv2.LINE_AA)

    def health_row(self, poses, trees, path_upto, current, width, suffix, fused=False):
        w1 = width // 2
        out = []
        for kind, w in (("ndvi", w1), ("pri", width - w1)):
            cv = Canvas(self.extent, width=w, height=self.fh)
            n = sum(1 for t in trees if t.get("confident", False))
            name = "NDVI" if kind == "ndvi" else ("PRI" if self.short else "PRI (sunlit foliage)")
            if self.short:
                suffix = suffix.replace(" (final)", ", final")
            out.append(self.health_panel(kind, poses, trees, path_upto, current, f"Tree {name}: {n} confident trees{suffix}",
                                         cv, fused))
        return np.hstack(out)

    def _legend(self, img):
        u = self.ui_bar  # the same size as the NDVI / PRI colour bars
        U = lambda v: int(round(v * u))  # noqa: E731
        th = max(1, int(round(u)))
        w = U(22)
        x, y = img.shape[1] - U(30) - w * self.vmax, int(round(44 * self.ui_title)) + U(16)
        cv2.rectangle(img, (x - U(10), y - U(8)), (img.shape[1] - U(18), y + U(70)), (255, 255, 255), -1)
        cv2.putText(img, "captures a tree was detected in", (x, y + U(6)), FONT, 0.45 * u, (0, 0, 0), th, cv2.LINE_AA)
        for n in range(1, self.vmax + 1):
            x0 = x + (n - 1) * w
            cv2.rectangle(img, (x0, y + U(14)), (x0 + w - 2, y + U(30)), self.colour(n), -1)
            lab = f"{n}+" if n == self.vmax else str(n)
            cv2.putText(img, lab, (x0 + 2, y + U(46)), FONT, 0.4 * u, (0, 0, 0), th, cv2.LINE_AA)
        cv2.putText(img, "light: not (yet) confident", (x, y + U(64)), FONT, 0.42 * u, (0, 0, 0), th, cv2.LINE_AA)

    # ---- frames -----------------------------------------------------------------------------------------------------
    def state_frame(self, s, n_total, closures=()):
        self._use(s)
        k = s["idx"]
        nobs_of = dict(zip(s["tree_ids"].tolist(), s["nobs"].tolist()))
        conf = s.get("confident", np.ones(len(s["tree_ids"]), bool))
        conf_of = dict(zip(s["tree_ids"].tolist(), conf.tolist()))
        nan = np.full(len(s["tree_ids"]), np.nan)
        ndvi, pri = s.get("ndvi", nan), s.get("pri", nan)
        health_of = {int(i): (a, b) for i, a, b in zip(s["tree_ids"], ndvi, pri)}
        crown_trees = s["crown_trees"]
        new = sum(t is not None and nobs_of.get(t, 1) == 1 for t in crown_trees)
        c = self.caps[k]
        cap = c["name"].split("_", 1)[-1] if self.short else c["name"]
        if self.short:
            title = (f"{cap} · line {c['line']} · {len(crown_trees)} crowns, {new} new" if c.get("mapping", True)
                     else f"{cap} · line {c['line']} · localisation only")
        elif c.get("mapping", True):
            title = (f"{c['name']}  ({k + 1}/{n_total}, line {c['line']}): {len(crown_trees)} crowns, "
                     f"{len(crown_trees) - new} re-detected, {new} new")
        else:
            title = (f"{c['name']}  ({k + 1}/{n_total}, line {c['line']}): localisation only "
                     f"({(c.get('gate') or {}).get('reason', 'off transect')})")
        left = self.capture_panel(k, crown_trees, nobs_of, title, conf_of, health_of)
        trees = [dict(id=int(i), nobs=int(n), rep=tuple(r), pos=p, confident=bool(cf), ndvi=a, pri=b)
                 for i, n, r, p, cf, a, b in zip(s["tree_ids"], s["nobs"], s["rep"], s["pos"], conf, ndvi, pri)]
        absorbed = f", {s['absorbed']} fragments absorbed" if "absorbed" in s else ""
        right = self.map_panel(s["poses"], trees, k, k, set(crown_trees),
                               (f"Map: {len(trees)} trees, {int(conf.sum())} confident" if self.short else
                                f"Map so far: {len(trees)} trees ({int(conf.sum())} confident{absorbed}), "
                                f"{k + 1} captures"), closures=closures)
        top = np.hstack([left, right])
        return np.vstack([top, self.health_row(s["poses"], trees, k, k, top.shape[1], "")])

    def final_frame(self):
        f = self.final
        self._use(f)
        k = len(self.caps) - 1
        nobs_of = {t["id"]: t["nobs"] for t in f["trees"]}
        conf_of = {t["id"]: t.get("confident", True) for t in f["trees"]}
        health_of = {t["id"]: (t.get("ndvi") if t.get("ndvi") is not None else np.nan,
                               t.get("pri") if t.get("pri") is not None else np.nan) for t in f["trees"]}
        n_conf = sum(conf_of.values())
        left = self.capture_panel(k, f["crown_trees"][k], nobs_of, (f"{self.caps[k]['name'].split('_', 1)[-1]} · last capture" if self.short
                                   else f"{self.caps[k]['name']} (last capture, final IDs)"),
                                  conf_of, health_of)
        right = self.map_panel(f["poses"], f["trees"], k, None, set(),
                               (f"Final map: {len(f['trees'])} trees, {n_conf} confident" if self.short
                                else f"Final map (after the full adjustment): {len(f['trees'])} trees, {n_conf} confident"),
                               fused=True, closures=f.get("closures", ()),
                               banner=not self.short)  # enlarged layout: the final map without a banner
        top = np.hstack([left, right])
        return np.vstack([top, self.health_row(f["poses"], f["trees"], k, None, top.shape[1], " (final)", fused=True)])

    def final_still(self, path, px_per_m=9.0):
        f = self.final
        self._use(f)
        cv = Canvas(self.extent, scale=px_per_m)
        n_conf = sum(t.get("confident", True) for t in f["trees"])
        img = self.map_panel(f["poses"], f["trees"], len(self.caps) - 1, None, set(),
                             f"Flight {self.flight}: {len(f['trees'])} mapped trees ({n_conf} confident, the rest light) "
                             f"from {len(self.caps)} captures (fused outlines, colour = captures detected in)",
                             fused=True, cv=cv)
        cv2.imwrite(str(path), img)
        for kind in ("ndvi", "pri"):
            if kind == "pri" and not self.pri_on:
                continue
            name = "NDVI" if kind == "ndvi" else "PRI (sunlit foliage)"
            img = self.health_panel(kind, f["poses"], f["trees"], len(self.caps) - 1, None,
                                    f"Flight {self.flight}: tree {name} of {n_conf} confident trees (fused outlines)",
                                    cv, fused=True)
            cv2.imwrite(str(path.parent / f"map_final_{kind}.png"), img)


def _fit(img, max_width):
    if max_width and img.shape[1] > max_width:
        s = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return img


def _encode(frames_dir, n, out, rate, fps, hold):
    vf = f"pad=ceil(iw/2)*2:ceil(ih/2)*2,fps={fps},tpad=stop_mode=clone:stop_duration={hold}"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(rate), "-i",
                        str(frames_dir / "f_%05d.png"), "-vf", vf, "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        return
    first = cv2.imread(str(frames_dir / "f_00000.png"))
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (first.shape[1], first.shape[0]))
    rep = max(1, int(round(fps / rate)))
    for i in range(n):
        im = cv2.imread(str(frames_dir / f"f_{i:05d}.png"))
        for _ in range(rep * (1 if i < n - 1 else 1 + int(hold * rate))):
            vw.write(im)
    vw.release()


def make_video(run, rate=1.0, fps=10, hold=3.0, vmax=12, out=None, closure_show=3, max_width=2560, ui=1.0,
               no_pri_key=True, ui_title=None, ui_labels=None, ui_bar=None):
    run = Path(run)
    r = Renderer(run, vmax, ui, no_pri_key, ui_title, ui_labels, ui_bar)
    out = Path(out) if out else run / "video"
    out.mkdir(parents=True, exist_ok=True)
    r.final_still(out / "map_final_detections.png")
    events = [(i, ev) for i, s in enumerate(r.states) for ev in s.get("closures", [])]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        n = len(r.states)
        for i, s in enumerate(r.states):
            shown = [ev for j, ev in events if 0 <= i - j < closure_show]  # each closure stays up closure_show captures
            img = _fit(r.state_frame(s, n, shown), max_width)
            cv2.imwrite(str(tmp / f"f_{i:05d}.png"), img)
            if any(j == i for j, _ in events):
                cv2.imwrite(str(out / f"closure_{i + 1:04d}.png"), img)
        cv2.imwrite(str(tmp / f"f_{n:05d}.png"), _fit(r.final_frame(), max_width))
        cv2.imwrite(str(out / "frame_final.png"), cv2.imread(str(tmp / f"f_{n:05d}.png")))
        mid = n // 2
        cv2.imwrite(str(out / f"frame_{mid + 1:04d}.png"), cv2.imread(str(tmp / f"f_{mid:05d}.png")))
        _encode(tmp, n + 1, out / "live_mapping.mp4", rate, fps, hold)
    print(f"{out / 'live_mapping.mp4'}: {n} captures at {rate} per second + final map {hold} s, {len(events)} loop "
          f"closures shown; {out / 'map_final_detections.png'}", flush=True)
    return out
