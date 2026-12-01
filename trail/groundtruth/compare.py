"""compare-mosaic: one mapper run checked against the Pix4D orthomosaic (flights 0010 / 0011).

Inputs: the run (history.pkl, captures.csv, tree_outlines.geojson), the frame-to-mosaic registration of its flight
(groundtruth.registration; register-mosaic writes new ones) and the crowns detected on the mosaic (groundtruth.crowns;
mosaic-crowns writes new ones). The registered poses do not depend on the mapper.

(a) Capture positions. The run's fitted capture positions, and as references the raw GPS tags and the lag-corrected GPS
    tags, against the registered positions: residuals after ONE robust similarity for the whole flight (Pix4D's
    absolute position and scale are not ours; Umeyama refitted on residuals < max(3 x 1.4826 x median, 1 m)),
    median / p90; pass offset = median |mean residual| over lines with >= pass_min_captures registered captures;
    consecutive motion error = |(p_k - p_k-1) - (r_k - r_k-1)| over consecutive captures that are both registered.
(b) Tree IDs. Every crown sighting of a registered capture is projected with that capture's registered pose and assigned
    to the mosaic crown it overlaps most (intersection >= min_overlap of the smaller outline; with clear > 0 the best
    overlap must also be >= clear x the second best). Merged trees = same-ID sightings on different mosaic crowns
    (share of sightings off their tree's main crown); split trees = one mosaic crown under several IDs (IDs per crown).
    Same-ID sighting pairs more than cross_pass_s apart on different mosaic crowns are the cross-pass merge rate; the
    same over consecutive captures is the check's noise floor (registration, outlines). The label-free proxy of
    evaluate.py (fitted-pose outlines overlapping < proxy_overlap of the smaller one) is cross-tabulated against it.
    Computed for all sightings and for sightings within nadir_m of the capture's nadir point (less relief displacement).
(c) Figure (2 x 2). Final map: the run's fused outlines of confident trees moved by the similarity of (a); matched one-
    to-one to mosaic crowns by IoU >= match_iou (greedy, best first). Sightings: crowns not cut by the frame edge,
    projected with the registered poses, coloured by tree ID. Chance level: the same after moving our outlines by a
    random chance_shift_m (8 directions), averaged.

Writes <groundtruth out>/<run name>/report.md, report.json and map_on_mosaic.png.
"""
import json
import math
import time
from datetime import datetime

import numpy as np

from ..core.geometry import Camera, ll_to_utm
from ..mapping.evaluate import polygon_overlap
from .common import (Mosaic, crowns_path, load_crowns, load_run, out_dir, read_registration, ref_pose,
                     registration_path, robust_similarity, run_flight)

SECTION_DEFAULTS = dict(
    run=None,
    out=None,
    pass_min_captures=3,
    cross_pass_s=30.0,
    nadir_m=10.0,
    min_overlap=0.5,
    clear=0.0,
    proxy_overlap=0.3,
    match_iou=0.3,
    chance_shift_m=[6.0, 12.0],
    zoom_m=32.0,
    figure=True,
)


# ---- (a) capture positions ----------------------------------------------------------------------------------------
def capture_positions(rows, reg, min_caps):
    idx = {r["image"]: k for k, r in enumerate(rows)}
    names = [r["image"] for r in rows if r["image"] in reg]
    Y = np.array([reg[n][:2] for n in names])
    lines = np.array([int(rows[idx[n]]["line"]) for n in names])
    kinds = [("fitted", "fitted_east", "fitted_north"), ("GPS tags", "gps_east", "gps_north")]
    if "gps_lag_corrected_east" in rows[0]:
        kinds.append(("GPS lag-corrected", "gps_lag_corrected_east", "gps_lag_corrected_north"))
    out, fitted_sim = {}, None
    q = lambda v: dict(median=round(float(np.median(v)), 2), p90=round(float(np.percentile(v, 90)), 2))  # noqa: E731
    for label, ce, cn in kinds:
        X = np.array([[float(rows[idx[n]][ce]), float(rows[idx[n]][cn])] for n in names])
        s, R, t, keep = robust_similarity(X, Y)
        Xm = s * X @ R.T + t
        res = Y - Xm
        e = np.linalg.norm(res, axis=1)
        offs = [np.linalg.norm(res[lines == L].mean(0)) for L in np.unique(lines) if (lines == L).sum() >= min_caps]
        cons = [np.linalg.norm((Xm[j + 1] - Xm[j]) - (Y[j + 1] - Y[j]))
                for j, (a, b) in enumerate(zip(names, names[1:])) if idx[b] - idx[a] == 1]
        out[label] = dict(captures=len(names), similarity=dict(scale=round(s, 4),
                                                              rotation_deg=round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2),
                                                              used=int(keep.sum())),
                          residual_m=q(e), pass_offset_m=round(float(np.median(offs)), 2) if offs else None,
                          lines=len(offs), consecutive_motion_error_m=q(cons) if cons else None,
                          consecutive_pairs=len(cons), consecutive_over_5m=int(np.sum(np.array(cons) > 5)))
        if label == "fitted":
            fitted_sim = (s, R, t, keep, X, Y)
    return out, fitted_sim


# ---- (b) tree IDs vs mosaic crowns -----------------------------------------------------------------------------------
class CrownIndex:
    """Mosaic crown polygons with centroid lookup."""

    def __init__(self, polys):
        self.polys = polys
        self.cen = np.array([p.mean(0) for p in polys])

    def near(self, c, r=12.0):
        return np.nonzero(np.linalg.norm(self.cen - c, axis=1) < r)[0]

    def assign(self, poly, min_overlap=0.5, clear=0.0):
        """Index of the mosaic crown this outline lies on (intersection >= min_overlap of the smaller), else None."""
        best, bi, second = None, 0.0, 0.0
        for i in self.near(poly.mean(0)):
            inter, a, b = polygon_overlap(poly, self.polys[i])
            if not inter:
                continue
            if inter / min(a, b) >= min_overlap and inter > bi:
                best, bi, second = i, inter, max(second, bi)
            else:
                second = max(second, inter)
        return best if bi >= clear * second else None


def _impurity(groups, keep=lambda g: True):
    """Share of members off their group's main value; groups with >= 2 members on each of >= 2 values; groups."""
    tot = bad = n_multi = n = 0
    for g, v in groups.items():
        if len(v) < 2 or not keep(g):
            continue
        _, cnt = np.unique(v, return_counts=True)
        tot += len(v)
        bad += len(v) - cnt.max()
        n_multi += int((cnt >= 2).sum() >= 2)
        n += 1
    return bad / max(tot, 1), n_multi, n


def tree_ids(h, reg, crowns, sec, nadir_m=math.inf):
    cam, caps, final = Camera(h["camera"]), h["caps"], h["final"]
    poses = np.asarray(final["poses"], float)
    conf = {t["id"] for t in final["trees"] if t["confident"]}
    ntrees = len({t for ids in final["crown_trees"] for t in ids if t is not None})
    S = []  # (cap idx, crown idx, tree, time, mosaic crown, fitted-pose outline)
    for k, c in enumerate(caps):
        if c["name"] not in reg:
            continue
        pr = ref_pose(reg[c["name"]], c["H0"])
        ids = final["crown_trees"][k]
        for j, ol in enumerate(c["outlines"]):
            tree = ids[j] if j < len(ids) else None
            if tree is None:
                continue
            g = cam.ground_pts(pr, c["H0"], np.asarray(ol, float))
            if np.linalg.norm(g.mean(0) - pr[:2]) > nadir_m:
                continue
            S.append((k, j, tree, c["t"], crowns.assign(g, sec["min_overlap"], sec["clear"]),
                      cam.ground_pts(poses[k], c["H0"], np.asarray(ol, float))))
    A = [s for s in S if s[4] is not None]
    by_tree, by_crown = {}, {}
    for s in A:
        by_tree.setdefault(s[2], []).append(s[4])
        by_crown.setdefault(s[4], []).append(s[2])
    merged, merged_conf, split = _impurity(by_tree), _impurity(by_tree, lambda g: g in conf), _impurity(by_crown)
    ids_per_crown = np.mean([len(set(v)) for v in by_crown.values() if len(v) >= 2]) if by_crown else math.nan
    cross = dict(same=0, different=0)
    within = dict(same=0, different=0)
    proxy = {"proxy wrong, mosaic different": 0, "proxy wrong, mosaic same": 0,
             "proxy ok, mosaic different": 0, "proxy ok, mosaic same": 0}
    for a in range(len(A)):
        sa = A[a]
        for sb in A[a + 1:]:
            if sa[2] != sb[2] or sa[0] == sb[0]:
                continue
            same = sa[4] == sb[4]
            if abs(sb[3] - sa[3]) > sec["cross_pass_s"]:
                cross["same" if same else "different"] += 1
                inter, aa, ab = polygon_overlap(sa[5], sb[5])
                ok = bool(aa and inter / min(aa, ab) >= sec["proxy_overlap"])
                proxy[f"proxy {'ok' if ok else 'wrong'}, mosaic {'same' if same else 'different'}"] += 1
            elif abs(sa[0] - sb[0]) == 1:
                within["same" if same else "different"] += 1
    share = lambda d: round(d["different"] / max(d["same"] + d["different"], 1), 6)  # noqa: E731
    return dict(nadir_m=None if math.isinf(nadir_m) else nadir_m, trees=ntrees, confident=len(conf),
                sightings_in_registered_captures=len(S), sightings_on_mosaic_crown=len(A),
                on_mosaic_crown_share=round(len(A) / max(len(S), 1), 6),
                merged=dict(off_main_crown_share=round(merged[0], 6), trees_with_2plus_sightings=merged[2],
                            trees_2plus_on_each_of_2plus_crowns=merged[1],
                            confident_off_main_crown_share=round(merged_conf[0], 6),
                            confident_trees_with_2plus_sightings=merged_conf[2],
                            confident_2plus_on_each_of_2plus_crowns=merged_conf[1]),
                split=dict(off_main_id_share=round(split[0], 6), ids_per_crown=round(float(ids_per_crown), 6),
                           crowns_with_2plus_sightings=split[2], crowns_2plus_ids_of_2plus_sightings=split[1]),
                cross_pass=dict(pairs=cross["same"] + cross["different"], different_crown_share=share(cross)),
                consecutive=dict(pairs=within["same"] + within["different"], different_crown_share=share(within)),
                proxy_vs_mosaic=proxy)


# ---- (c) figure -------------------------------------------------------------------------------------------------------
BLUE, ORANGE, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def map_on_mosaic(run, h, reg, crowns, mos, img_rgb, sim, sec, flight, out_png):
    """Stats of the final map and of the registered sightings on the mosaic crowns, and the 2 x 2 figure."""
    cam, caps, final, zone = Camera(h["camera"]), h["caps"], h["final"], h["zone"]
    fitted = np.asarray(final["poses"], float)
    idx = {c["name"]: k for k, c in enumerate(caps)}
    s, R, t, keep, X, Y = sim
    res = np.linalg.norm(s * X @ R.T + t - Y, axis=1)
    to_map = lambda xy: s * np.asarray(xy, float) @ R.T + t  # noqa: E731
    align = dict(captures=len(X), used=int(keep.sum()), scale=round(s, 4),
                 rotation_deg=round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 2),
                 shift_m=[round(float(v), 2) for v in to_map(X.mean(0)) - X.mean(0)],
                 capture_residual_m=dict(median=round(float(np.median(res[keep])), 2),
                                         p90=round(float(np.percentile(res[keep], 90)), 2)))
    covered = mos.covered

    trees = []
    for f in json.loads((run / "tree_outlines.geojson").read_text())["features"]:
        g = f["geometry"]
        if g is None or g["type"] != "Polygon":
            continue
        ring = np.array(g["coordinates"][0], float)
        x, y = ll_to_utm(ring[:, 1], ring[:, 0], zone)
        poly = to_map(np.column_stack([x, y]))
        if covered(poly.mean(0)):
            trees.append(dict(id=int(f["properties"]["crown_id"]), conf=bool(f["properties"]["confident"]), poly=poly))
    conf_trees = [tr for tr in trees if tr["conf"]]
    mos_in = [i for i, p in enumerate(crowns.polys) if covered(p.mean(0))]

    def match_trees(polys, shift=np.zeros(2)):
        cand = []
        for a, p in enumerate(polys):
            p = p + shift
            for b in crowns.near(p.mean(0)):
                inter, aa, ab = polygon_overlap(p, crowns.polys[b])
                if inter and inter / (aa + ab - inter) >= sec["match_iou"]:
                    cand.append((inter / (aa + ab - inter), a, b))
        used_a, used_b, m = set(), set(), []
        for iou, a, b in sorted(cand, reverse=True):
            if a not in used_a and b not in used_b:
                used_a.add(a), used_b.add(b), m.append((a, b, iou))
        return m

    rng = np.random.default_rng(0)
    lo_s, hi_s = sec["chance_shift_m"]
    shifts = [rng.uniform(lo_s, hi_s) * np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 4 + 0.3]
    m_conf = match_trees([tr["poly"] for tr in conf_trees])
    m_all = match_trees([tr["poly"] for tr in trees])
    chance_conf = np.mean([len(match_trees([tr["poly"] for tr in conf_trees], sh)) for sh in shifts])
    matched_ids = {conf_trees[a]["id"] for a, _, _ in m_conf}
    on = lambda p: crowns.assign(p, sec["min_overlap"])  # noqa: E731

    sights = []
    for n, rp in reg.items():
        if n not in idx:
            continue
        k = idx[n]
        c = caps[k]
        pr = ref_pose(rp, c["H0"])
        ids = final["crown_trees"][k]
        for j, ol in enumerate(c["outlines"]):
            tid = ids[j] if j < len(ids) else None
            if tid is None or c["edge"][j]:  # crowns cut by the frame edge: partial outlines, left out
                continue
            pg = cam.ground_pts(pr, c["H0"], np.asarray(ol, float))
            if not covered(pg.mean(0)):
                continue
            pf = to_map(cam.ground_pts(fitted[k], c["H0"], np.asarray(ol, float)))
            sights.append(dict(cap=n, line=c["line"], tree=int(tid), poly=pg, poly_fit=pf, on=on(pg)))
    on_ref = float(np.mean([sg["on"] is not None for sg in sights])) if sights else math.nan
    on_fit = float(np.mean([on(sg["poly_fit"]) is not None for sg in sights])) if sights else math.nan
    sub = sights[::4]
    on_chance = float(np.mean([np.mean([on(sg["poly"] + sh) is not None for sg in sub]) for sh in shifts])) if sub else math.nan
    stats = dict(alignment_similarity=align, mosaic_crowns_in_coverage=len(mos_in), our_trees_in_coverage=len(trees),
                 confident_in_coverage=len(conf_trees), confident_matched=len(m_conf),
                 confident_matched_share=round(len(m_conf) / max(len(conf_trees), 1), 3),
                 confident_matched_chance=round(float(chance_conf) / max(len(conf_trees), 1), 3),
                 mosaic_crowns_matched_by_confident=round(len(m_conf) / max(len(mos_in), 1), 3),
                 all_trees_matched=len(m_all),
                 matched_median_iou=round(float(np.median([i for _, _, i in m_conf])), 3) if m_conf else None,
                 sightings=len(sights), registered_captures=len([n for n in reg if n in idx]),
                 sightings_on_mosaic_crown_registered_pose=round(on_ref, 3),
                 sightings_on_mosaic_crown_fitted_pose_plus_similarity=round(on_fit, 3),
                 sightings_on_mosaic_crown_chance=round(on_chance, 3))
    if sec["figure"] and trees and sights:
        stats["zoom_window_utm"] = _figure(trees, conf_trees, matched_ids, sights, crowns, mos_in, mos, img_rgb, stats,
                                           sec["zoom_m"], flight, run.name, out_png)
    return stats


def _figure(trees, conf_trees, matched_ids, sights, crowns, mos_in, mos, img, stats, ZOOM, flight, run_name, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import cv2
    HALO = [pe.withStroke(linewidth=2.6, foreground="black", alpha=0.55)]
    T = mos.transform

    # zoom window: the most mosaic crowns carrying sightings from >= 2 lines
    lines_on = {}
    for sg in sights:
        if sg["on"] is not None:
            lines_on.setdefault(sg["on"], set()).add(sg["line"])
    multi = np.array([crowns.cen[b] for b, ls in lines_on.items() if len(ls) >= 2])
    allp = np.vstack([tr["poly"] for tr in trees] + [sg["poly"] for sg in sights])
    lo, hi = allp.min(0), allp.max(0)
    best_c, best_n = (lo + hi) / 2, -1
    for cx in np.arange(lo[0] + ZOOM / 2, hi[0] - ZOOM / 2, 2.0):
        for cy in np.arange(lo[1] + ZOOM / 2, hi[1] - ZOOM / 2, 2.0):
            if not mos.covered((cx, cy)):
                continue
            n = int((np.abs(multi - [cx, cy]) < ZOOM / 2 - 3).all(1).sum()) if len(multi) else 0
            if n > best_n:
                best_c, best_n = np.array([cx, cy]), n
    zlo, zhi = best_c - ZOOM / 2, best_c + ZOOM / 2

    def background(ax, lo, hi, cell):
        c0, c1 = int((lo[0] - T.c) / T.a), int(np.ceil((hi[0] - T.c) / T.a))
        r0, r1 = int((hi[1] - T.f) / T.e), int(np.ceil((lo[1] - T.f) / T.e))
        c0, r0 = max(c0, 0), max(r0, 0)
        crop = img[r0:r1, c0:c1]
        f = T.a / cell
        if f < 1:
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        x0, y0 = T.c + c0 * T.a, T.f + r0 * T.e
        ax.imshow(crop, extent=[x0, x0 + (c1 - c0) * T.a, y0 + (r1 - r0) * T.e, y0], interpolation="bilinear")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    def outline(ax, p, color, lw=1.4, ls="-", alpha=1.0, halo=True, z=3):
        q = np.vstack([p, p[:1]])
        ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, ls=ls, alpha=alpha, zorder=z,
                path_effects=HALO if halo else None, solid_capstyle="round")

    def mosaic_crowns(ax, lo, hi, lw=1.1):
        for i in mos_in:
            p = crowns.polys[i]
            if (p.max(0) >= lo).all() and (p.min(0) <= hi).all():
                outline(ax, p, "white", lw=lw, ls=(0, (3, 2)), halo=False, z=2)

    def scalebar(ax, lo, hi, m):
        x, y = lo[0] + 0.04 * (hi[0] - lo[0]), lo[1] + 0.05 * (hi[1] - lo[1])
        ax.plot([x, x + m], [y, y], color="white", lw=3, solid_capstyle="butt", path_effects=HALO, zorder=6)
        ax.text(x + m / 2, y + 0.02 * (hi[1] - lo[1]), f"{m:g} m", color="white", ha="center", va="bottom",
                fontsize=10, path_effects=HALO, zorder=6)

    pad = 3.0
    olo = np.maximum(lo - pad, [T.c, T.f + img.shape[0] * T.e])
    ohi = np.minimum(hi + pad, [T.c + img.shape[1] * T.a, T.f])
    fig, axs = plt.subplots(2, 2, figsize=(20, 19),
                            gridspec_kw=dict(height_ratios=[(ohi[1] - olo[1]) / (ohi[0] - olo[0]), 1]))
    fig.patch.set_facecolor("#fcfcfb")

    ax = axs[0, 0]  # (a) final map, overview
    background(ax, olo, ohi, 0.1)
    mosaic_crowns(ax, olo, ohi, lw=0.8)
    for tr in conf_trees:
        outline(ax, tr["poly"], BLUE if tr["id"] in matched_ids else ORANGE, lw=1.3)
    ax.add_patch(plt.Rectangle(zlo, ZOOM, ZOOM, fill=False, ec="white", lw=2.2, zorder=5))
    scalebar(ax, olo, ohi, 20)
    ax.set_title(f"(a) Final map: {len(conf_trees)} confident trees, one similarity for the whole flight\n"
                 f"{stats['confident_matched']} ({stats['confident_matched_share']:.0%}) overlap a mosaic crown "
                 f"one-to-one (IoU >= 0.3); chance {stats['confident_matched_chance']:.0%}", fontsize=13, color=INK,
                 loc="left")

    ax = axs[0, 1]  # (b) sightings with registered poses, overview
    background(ax, olo, ohi, 0.1)
    mosaic_crowns(ax, olo, ohi, lw=0.8)
    for sg in sights:
        outline(ax, sg["poly"], BLUE if sg["on"] is not None else ORANGE, lw=0.7, alpha=0.55, halo=False)
    ax.add_patch(plt.Rectangle(zlo, ZOOM, ZOOM, fill=False, ec="white", lw=2.2, zorder=5))
    scalebar(ax, olo, ohi, 20)
    ax.set_title(f"(b) {len(sights)} crown sightings (not cut by the frame edge) of {stats['registered_captures']} "
                 f"captures, each placed\nwith its mosaic-registered pose: "
                 f"{stats['sightings_on_mosaic_crown_registered_pose']:.0%} lie on a mosaic crown (chance "
                 f"{stats['sightings_on_mosaic_crown_chance']:.0%}; with the map's own poses "
                 f"{stats['sightings_on_mosaic_crown_fitted_pose_plus_similarity']:.0%})", fontsize=13, color=INK,
                 loc="left")

    ax = axs[1, 0]  # (c) final map, zoom
    background(ax, zlo, zhi, T.a)
    mosaic_crowns(ax, zlo, zhi, lw=1.4)
    for tr in conf_trees:
        c = tr["poly"].mean(0)
        if ((c > zlo) & (c < zhi)).all():
            outline(ax, tr["poly"], BLUE if tr["id"] in matched_ids else ORANGE, lw=2.2)
            ax.text(*c, str(tr["id"]), color="white", fontsize=10, ha="center", va="center", path_effects=HALO,
                    zorder=6)
    scalebar(ax, zlo, zhi, 5)
    ax.set_title("(c) Zoom: final map (confident trees, labelled with tree ID)", fontsize=13, color=INK, loc="left")

    ax = axs[1, 1]  # (d) sightings in the zoom, one colour per tree ID (neighbours get different colours)
    background(ax, zlo, zhi, T.a)
    mosaic_crowns(ax, zlo, zhi, lw=1.4)
    zs = [sg for sg in sights if ((sg["poly"].mean(0) > zlo) & (sg["poly"].mean(0) < zhi)).all()]
    cen = {}
    for sg in zs:
        cen.setdefault(sg["tree"], []).append(sg["poly"].mean(0))
    cen = {k: np.median(v, axis=0) for k, v in cen.items()}
    col = {}
    for k in sorted(cen, key=lambda k: -sum(sg["tree"] == k for sg in zs)):
        near = {col[o] for o in col if np.linalg.norm(cen[o] - cen[k]) < 9}
        col[k] = next((c for c in SLOTS if c not in near), SLOTS[len(col) % len(SLOTS)])
    for sg in zs:
        outline(ax, sg["poly"], col[sg["tree"]], lw=1.5, alpha=0.9, halo=True)
    for k, c in cen.items():
        n_lines = len({sg["line"] for sg in zs if sg["tree"] == k})
        ax.text(*c, f"{k}", color="white", fontsize=10, ha="center", va="center", path_effects=HALO, zorder=6,
                fontweight="bold" if n_lines >= 2 else "normal")
    scalebar(ax, zlo, zhi, 5)
    ax.set_title(f"(d) Zoom: the {len(zs)} sightings with registered poses, one colour per tree ID\n"
                 "(same colour stacked on one white crown = the same tree recognised again)", fontsize=13, color=INK,
                 loc="left")

    leg = [Line2D([], [], color="white", lw=1.6, ls=(0, (3, 2)),
                  path_effects=[pe.withStroke(linewidth=3.4, foreground=INK2)],
                  label="crown detected on the Pix4D mosaic"),
           Line2D([], [], color=BLUE, lw=2.2, label="ours: overlaps a mosaic crown"),
           Line2D([], [], color=ORANGE, lw=2.2, label="ours: no mosaic crown there (wrong place, or the mosaic missed it)")]
    fig.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, 0.022), ncol=3, fontsize=12, frameon=False,
               labelcolor=INK)
    for a in axs.flat:
        a.set_facecolor("#2b2b2a")
    fig.text(0.01, 0.004, f"Flight {flight}, run {run_name}. Pix4D mosaic rendered as an RGB composite. The mosaic "
             "crowns cover about half of the trees (few in the dark centre), so orange is not necessarily wrong.",
             fontsize=11, color=INK2)
    plt.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out_png, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    return [round(float(v), 1) for v in (*zlo, *zhi)]


# ---- report -----------------------------------------------------------------------------------------------------------
def _pct(v):
    return f"{100 * v:.1f}%"


def write_report(path, R):
    a, ids, fig = R["capture_positions"], R["tree_ids"], R.get("map_on_mosaic")
    L = [f"# {R['run_name']} vs the Pix4D mosaic (flight {R['flight']})", "",
         f"Run `{R['run']}`; registration `{R['registration']}` ({R['registered_captures']} of {R['captures']} captures "
         f"registered); mosaic crowns `{R['mosaic_crowns']}` ({R['mosaic_crowns_n']}). Written {R['written']}.", "",
         "## Capture positions vs the mosaic-registered positions", "",
         "Residual after one robust similarity for the whole flight; pass offset = median |mean residual| per line; "
         "consecutive motion error over consecutive captures both registered.", "",
         "| Poses | Captures | Scale | Residual median / p90 | Pass offset (lines) | Consecutive motion error median / p90 (pairs, > 5 m) |",
         "|---|---|---|---|---|---|"]
    for k, v in a.items():
        c, po = v["consecutive_motion_error_m"], v["pass_offset_m"]
        L.append(f"| {k} | {v['captures']} | {v['similarity']['scale']:.3f} | {v['residual_m']['median']:.2f} / "
                 f"{v['residual_m']['p90']:.2f} m | {'-' if po is None else f'{po:.2f} m'} ({v['lines']}) | "
                 + (f"{c['median']:.2f} / {c['p90']:.2f} m ({v['consecutive_pairs']}, {v['consecutive_over_5m']})" if c else "-")
                 + " |")
    al, nd = ids["all"], ids["near_nadir"]
    rows = [
        ("Trees / confident", lambda d: f"{d['trees']} / {d['confident']}"),
        ("Sightings in registered captures / on a mosaic crown",
         lambda d: f"{d['sightings_in_registered_captures']} / {d['sightings_on_mosaic_crown']} "
                   f"({_pct(d['on_mosaic_crown_share'])})"),
        ("**Cross-pass same-ID pairs on different mosaic crowns** (pairs)",
         lambda d: f"**{_pct(d['cross_pass']['different_crown_share'])}** ({d['cross_pass']['pairs']})"),
        ("Consecutive captures, same check (noise floor; pairs)",
         lambda d: f"{_pct(d['consecutive']['different_crown_share'])} ({d['consecutive']['pairs']})"),
        ("Merged: sightings off their tree's main mosaic crown (trees)",
         lambda d: f"{_pct(d['merged']['off_main_crown_share'])} ({d['merged']['trees_with_2plus_sightings']})"),
        ("Merged, confident trees only (trees)",
         lambda d: f"{_pct(d['merged']['confident_off_main_crown_share'])} "
                   f"({d['merged']['confident_trees_with_2plus_sightings']})"),
        ("Trees with >= 2 sightings on each of >= 2 mosaic crowns",
         lambda d: f"{d['merged']['trees_2plus_on_each_of_2plus_crowns']}"),
        ("Split: sightings off the mosaic crown's main ID", lambda d: _pct(d["split"]["off_main_id_share"])),
        ("**IDs per mosaic crown**", lambda d: f"**{d['split']['ids_per_crown']:.2f}**"),
        ("Mosaic crowns with >= 2 IDs of >= 2 sightings each",
         lambda d: f"{d['split']['crowns_2plus_ids_of_2plus_sightings']} of {d['split']['crowns_with_2plus_sightings']}"),
    ]
    L += ["", "## Tree IDs vs the mosaic crowns", "",
          "Each sighting of a registered capture, projected with the registered pose, is assigned to the mosaic crown it "
          "lies on. Merged = one ID on several mosaic crowns; split = one mosaic crown under several IDs.", "",
          f"| | All sightings | Within {nd['nadir_m']:g} m of nadir |", "|---|---|---|"]
    L += [f"| {lab} | {f(al)} | {f(nd)} |" for lab, f in rows]
    L += ["", "Label-free proxy (fitted-pose outlines of same-ID cross-pass pairs overlapping < 0.3 of the smaller) "
          "vs the mosaic, all sightings:", "", "| | Mosaic: same crown | Mosaic: different crowns |", "|---|---|---|",
          f"| Proxy ok | {al['proxy_vs_mosaic']['proxy ok, mosaic same']} | {al['proxy_vs_mosaic']['proxy ok, mosaic different']} |",
          f"| Proxy wrong | {al['proxy_vs_mosaic']['proxy wrong, mosaic same']} | "
          f"{al['proxy_vs_mosaic']['proxy wrong, mosaic different']} |"]
    if fig:
        s = fig["alignment_similarity"]
        L += ["", "## Map on the mosaic", "", "![map on mosaic](map_on_mosaic.png)", "",
              f"One similarity (fitted -> registered capture positions, {s['used']} of {s['captures']} captures used): "
              f"scale {s['scale']}, rotation {s['rotation_deg']} deg, shift {s['shift_m']} m; captures still "
              f"{s['capture_residual_m']['median']} m off (median, p90 {s['capture_residual_m']['p90']} m).", "",
              "| Measure | Value | Chance |", "|---|---|---|",
              f"| Confident trees matching a mosaic crown one-to-one (IoU >= 0.3) | {fig['confident_matched']} of "
              f"{fig['confident_in_coverage']} ({_pct(fig['confident_matched_share'])}), median IoU "
              f"{fig['matched_median_iou']} | {_pct(fig['confident_matched_chance'])} |",
              f"| Mosaic crowns matched by a confident tree | {_pct(fig['mosaic_crowns_matched_by_confident'])} of "
              f"{fig['mosaic_crowns_in_coverage']} | |",
              f"| Sightings on a mosaic crown, registered poses | {_pct(fig['sightings_on_mosaic_crown_registered_pose'])} "
              f"of {fig['sightings']} | {_pct(fig['sightings_on_mosaic_crown_chance'])} |",
              f"| Sightings on a mosaic crown, the map's poses + the similarity | "
              f"{_pct(fig['sightings_on_mosaic_crown_fitted_pose_plus_similarity'])} | |"]
    path.write_text("\n".join(L) + "\n")


def run(cfg):
    from ..mapping.run import replay_out
    sec = cfg.section("compare_mosaic", SECTION_DEFAULTS)
    t0 = time.time()
    run_dir = cfg.path(sec["run"]) if sec["run"] else replay_out(cfg)
    h, rows = load_run(run_dir)
    flight = run_flight(rows)
    reg_path, cr_path = registration_path(cfg, flight), crowns_path(cfg)
    if not reg_path.exists():
        raise SystemExit(f"no mosaic registration for {flight} ({reg_path}): the Pix4D mosaic covers 0010SET / 0011SET; "
                         "run register-mosaic or set groundtruth.registration")
    out = cfg.path(sec["out"]) if sec["out"] else out_dir(cfg, run_dir.name)
    out.mkdir(parents=True, exist_ok=True)
    reg = read_registration(reg_path)
    crowns = CrownIndex(load_crowns(cr_path)[0])
    print(f"{run_dir.name} ({flight}): {len(reg)} registered captures, {len(crowns.polys)} mosaic crowns -> {out}",
          flush=True)
    a, sim = capture_positions(rows, reg, sec["pass_min_captures"])
    for k, v in a.items():
        print(f"  {k}: residual {v['residual_m']}, pass offset {v['pass_offset_m']} m, consecutive "
              f"{v['consecutive_motion_error_m']}", flush=True)
    ids = dict(all=tree_ids(h, reg, crowns, sec), near_nadir=tree_ids(h, reg, crowns, sec, sec["nadir_m"]))
    for k, v in ids.items():
        print(f"  tree IDs ({k}): cross-pass different crowns {v['cross_pass']}, IDs per crown "
              f"{v['split']['ids_per_crown']}, noise floor {v['consecutive']}", flush=True)
    R = dict(run=str(run_dir), run_name=run_dir.name, flight=flight, registration=str(reg_path),
             registered_captures=len([n for n in reg if n in {c['name'] for c in h['caps']}]), captures=len(h["caps"]),
             mosaic_crowns=str(cr_path), mosaic_crowns_n=len(crowns.polys),
             written=datetime.now().isoformat(timespec="seconds"), settings={k: v for k, v in sec.items() if k != "out"},
             capture_positions=a, tree_ids=ids)
    mos = Mosaic(cfg)
    img, _ = mos.render(cfg)
    R["map_on_mosaic"] = map_on_mosaic(run_dir, h, reg, crowns, mos, np.ascontiguousarray(img[:, :, ::-1]), sim, sec,
                                       flight, out / "map_on_mosaic.png")
    R["seconds"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(R, indent=1, default=str))
    write_report(out / "report.md", R)
    print(f"-> {out / 'report.md'} ({R['seconds']} s)", flush=True)
