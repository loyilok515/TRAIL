"""Map outputs: fused tree outlines, per-tree health, CSV / GeoJSON files, map images (OpenCV only)."""
import csv
import json
from datetime import datetime, timezone

import cv2
import numpy as np

from ..core.geometry import utm_to_ll


# ---- per tree ---------------------------------------------------------------------------------------------------------
def tree_health(m, t, min_sun_frac):
    obs = [m.caps[ci].crowns[j] for ci, j in t.obs]
    inner = [c for c in obs if not c["edge"]] or obs
    w = np.array([c["area_px"] for c in inner], float)
    nd = np.array([c["ndvi"] for c in inner])
    pri = [(c["pri"], c["n_sun"]) for c in obs if c["pri"] is not None and c["sun_frac"] >= min_sun_frac]
    out = dict(ndvi=float((w * nd).sum() / w.sum()), ndvi_sd=float(nd.std()) if len(nd) > 1 else 0.0,
               veg_frac=float(np.mean([c["veg_frac"] for c in inner])),
               sun_frac=float(np.mean([c["sun_frac"] for c in obs])), pri=None, pri_sd=None, pri_sightings=len(pri))
    if pri:
        p, ws = np.array([x[0] for x in pri]), np.array([x[1] for x in pri], float)
        out.update(pri=float((ws * p).sum() / ws.sum()), pri_sd=float(p.std()) if len(p) > 1 else 0.0)
    return out


def inside_frame(cam, c, P, margin_m):
    """Which ground points P (k, 2) lie at least margin_m inside capture c's frame (current pose)."""
    uv = cam.pixel(c.pose, c.H0, P[:, 0], P[:, 1])
    mp = margin_m / cam.gsd(c.H0, c.pose[3])
    return (uv[:, 0] >= mp) & (uv[:, 0] <= cam.W - mp) & (uv[:, 1] >= mp) & (uv[:, 1] <= cam.H - mp)


def tree_quality(m, pos, partial, area):
    """Per-tree confidence as the online mapper had it at the end of the flight (Mapper.online_confident):
    - opportunities: mapped captures whose frame held the tree >= conf_margin_m inside its edges (counted online);
    - detection ratio: share of those captures in which the tree was detected;
    - confident: seen inside a frame at least once, >= conf_min_sightings sightings, ratio >= conf_min_ratio.
    Reported, not part of the decision: interior spread (RMS distance of interior sightings from the tree, also per
    crown radius; 'scattered' when above conf_max_spread_frac x radius) and area CV. Returns {tree id: dict}."""
    cfg, cam = m.cfg, m.cam
    out = {}
    for i in sorted(m.trees):
        t = m.trees[i]
        seen = {ci for ci, _ in t.obs}
        inner = [(ci, j) for ci, j in t.obs if not m.caps[ci].crowns[j]["edge"]]
        hits = len(seen & t.opp)
        ratio = hits / len(t.opp) if t.opp else 0.0
        if inner:
            xy = np.array([m.crown_ground(ci, j) for ci, j in inner])
            spread = float(np.sqrt((np.linalg.norm(xy - pos[i], axis=1) ** 2).mean()))
            areas = np.array([m.caps[ci].crowns[j]["area_px"] * cam.gsd(m.caps[ci].H0, m.caps[ci].pose[3]) ** 2
                              for ci, j in inner])
            area_cv = float(areas.std() / areas.mean()) if len(areas) > 1 else 0.0
            radius = float(np.sqrt((area[i] if area[i] > 0 else np.median(areas)) / np.pi))
        else:
            spread, area_cv, radius = float("nan"), float("nan"), float("nan")
        why = []
        if partial[i]:
            why.append("partial")
        if len(t.obs) < cfg["conf_min_sightings"]:
            why.append("few sightings")
        if ratio < cfg["conf_min_ratio"]:
            why.append("low detection ratio")
        confident = m.online_confident(t)  # the same three tests as `why`
        out[i] = dict(opportunities=len(t.opp), detected_in_opportunities=hits, detection_ratio=ratio,
                      interior_spread_m=spread, spread_per_radius=spread / radius if inner else float("nan"),
                      scattered=bool(inner and spread > cfg["conf_max_spread_frac"] * radius),
                      area_cv=area_cv, confident=confident, reasons=";".join(why))
    return out


def light(col, keep=0.3):
    """A colour washed towards white (unconfident trees)."""
    return tuple(int(255 - (255 - v) * keep) for v in col)


def representative(m, t):
    """(capture index, crown index) of a tree's most central interior sighting, else its largest."""
    cx, cy = m.cam.cx, m.cam.cy

    def key(o):
        c = m.caps[o[0]].crowns[o[1]]
        return (not c["edge"], -np.hypot(c["col"] - cx, c["row"] - cy) if not c["edge"] else c["area_px"])
    return max(t.obs, key=key)


def crown_polygon(m, ci, j):
    """A sighting's outline on the ground (UTM): projected at its tree's height under the current poses."""
    return m.crown_outline_ground(ci, j)


def fused_outline(m, t, cell):
    """Vote grid in map coordinates: cells inside a sighting's frame vote in / out, cells outside it do not vote, so
    crowns cut by the frame edge do not shrink the outline. Returns (polygon (k, 2) UTM or None, area m2, centroid)."""
    polys = [crown_polygon(m, ci, j) for ci, j in t.obs]
    allp = np.concatenate(polys)
    x0, y0 = allp.min(0) - 0.5
    x1, y1 = allp.max(0) + 0.5
    W, H = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((y1 - y0) / cell)) + 1

    def grid(p):
        return np.round(np.column_stack([(p[:, 0] - x0) / cell, (y1 - p[:, 1]) / cell])).astype(np.int32)
    inn, seen = np.zeros((H, W), np.int16), np.zeros((H, W), np.int16)
    for (ci, _), poly in zip(t.obs, polys):
        c = m.caps[ci]
        f, s = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
        cv2.fillPoly(f, [grid(m.cam.footprint(c.pose, c.H0))], 1)
        cv2.fillPoly(s, [grid(poly)], 1)
        seen += f
        inn += s & f
    mask = ((inn >= 1) & (2 * inn >= seen)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None, 0.0, None
    mask = (lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)[:, 0, :].astype(float)
    poly = np.column_stack([x0 + c[:, 0] * cell, y1 - c[:, 1] * cell])
    rr, cc = np.nonzero(mask)
    return poly, float(mask.sum() * cell * cell), np.array([x0 + cc.mean() * cell, y1 - rr.mean() * cell])


# ---- drawing ----------------------------------------------------------------------------------------------------------
_NDVI_STOPS = np.array([[0.30, 40, 40, 215], [0.60, 80, 230, 250], [0.90, 50, 150, 30]])  # NDVI, B, G, R


def ndvi_colour(v):
    v = float(np.clip(v, _NDVI_STOPS[0, 0], _NDVI_STOPS[-1, 0]))
    return tuple(int(np.interp(v, _NDVI_STOPS[:, 0], _NDVI_STOPS[:, k])) for k in (1, 2, 3))


def render_map(m, path, current=None, fused=None):
    caps = m.caps
    if not caps:
        return
    feet = [m.cam.footprint(c.pose, c.H0) for c in caps]
    allp = np.concatenate(feet)
    x0, y0 = allp.min(0) - 5
    x1, y1 = allp.max(0) + 5
    s = m.cfg["map_px_per_m"]
    W, H = int((x1 - x0) * s) + 1, int((y1 - y0) * s) + 60

    def px(p):
        p = np.asarray(p, float).reshape(-1, 2)
        return np.round(np.column_stack([(p[:, 0] - x0) * s, (y1 - p[:, 1]) * s])).astype(np.int32)
    img = np.full((H, W, 3), 255, np.uint8)
    for f in feet:
        cv2.polylines(img, [px(f)], True, (225, 225, 225), 1, cv2.LINE_AA)
    layer = img.copy()
    labels = []
    for t in m.trees.values():
        if fused is not None and fused.get(t.id) is not None and fused[t.id][0] is not None:
            poly = fused[t.id][0]
        else:
            poly = crown_polygon(m, *representative(m, t))
        h = tree_health(m, t, m.cfg["min_sun_frac"])
        conf = m.quality[t.id]["confident"] if t.id in m.quality else m.online_confident(t)
        col = ndvi_colour(h["ndvi"])
        cv2.fillPoly(layer, [px(poly)], col if conf else light(col), cv2.LINE_AA)
        cv2.polylines(img, [px(poly)], True, (60, 60, 60) if conf else (175, 175, 175), 1, cv2.LINE_AA)
        if t.pos is not None:
            labels.append((t.id, px(t.pos)[0]))
    img = cv2.addWeighted(layer, 0.55, img, 0.45, 0)
    for f in feet:
        cv2.polylines(img, [px(f)], True, (200, 200, 200), 1, cv2.LINE_AA)
    for tid, (u, v) in labels:
        cv2.putText(img, str(tid), (int(u) - 6, int(v) + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 0, 0), 1, cv2.LINE_AA)
    pts = px([c.pose[:2] for c in caps])
    gps = px([c.gps for c in caps])
    cv2.polylines(img, [pts], False, (200, 120, 30), 1, cv2.LINE_AA)
    for (u, v), (gu, gv), c in zip(pts, gps, caps):
        cv2.line(img, (int(u), int(v)), (int(gu), int(gv)), (150, 150, 150), 1, cv2.LINE_AA)
        cv2.drawMarker(img, (int(gu), int(gv)), (120, 120, 120), cv2.MARKER_TILTED_CROSS, 5, 1)
        cv2.circle(img, (int(u), int(v)), 3, (200, 120, 30) if c.mapping else (150, 150, 150), -1, cv2.LINE_AA)
    if current is not None:
        cv2.polylines(img, [px(feet[current])], True, (30, 30, 220), 2, cv2.LINE_AA)
    n_conf = sum((m.quality[t.id]["confident"] if t.id in m.quality else m.online_confident(t))
                 for t in m.trees.values())
    txt = (f"{len(caps)} captures, {len(m.trees)} trees ({n_conf} confident; light = unconfident) | fill: tree NDVI "
           f"0.3 (red) - 0.9 (green) | dots: fitted capture positions (grey: localisation only), crosses: GPS tags")
    cv2.putText(img, txt, (10, H - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"UTM {m.zone}N, {1 / s * 100:.0f} m per 100 px", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


# ---- files ------------------------------------------------------------------------------------------------------------
def _ll(m, xy):
    lat, lon = utm_to_ll(np.asarray(xy)[..., 0], np.asarray(xy)[..., 1], m.zone)
    return lat, lon


def _poly_ll(m, poly):
    lat, lon = _ll(m, poly)
    ring = [[round(float(a), 8), round(float(b), 8)] for a, b in zip(lon, lat)]
    return ring + ring[:1]


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds")


def write_snapshot_geojson(m, path):
    feats = []
    for t in m.trees.values():
        if t.pos is None:
            continue
        lat, lon = _ll(m, t.pos)
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[float(lon), float(lat)]),
                          properties=dict(kind="tree", crown_id=t.id, sightings=len(t.obs))))
    for c in m.caps:
        lat, lon = _ll(m, c.pose[:2])
        feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[float(lon), float(lat)]),
                          properties=dict(kind="capture", image=c.name, line=c.line)))
    path.write_text(json.dumps(dict(type="FeatureCollection", features=feats)))


def _stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return dict(median=round(float(np.median(v)), 1), p90=round(float(np.percentile(v, 90)), 1),
                max=round(float(np.max(v)), 1), mean=round(float(np.mean(v)), 1))


def write_all(m, extra):
    out, cfg, cam = m.out, m.cfg, m.cam
    fused = {t.id: fused_outline(m, t, cfg["vote_cell_m"]) for t in m.trees.values()}
    # tree positions: least-squares position if seen inside a frame, else the fused outline's centroid
    pos, partial = {}, {}
    for t in m.trees.values():
        inner = any(not m.caps[ci].crowns[j]["edge"] for ci, j in t.obs)
        partial[t.id] = not inner
        pos[t.id] = t.pos if inner or fused[t.id][2] is None else fused[t.id][2]
    q = m.quality = tree_quality(m, pos, partial, {t: fused[t][1] for t in fused})
    # crowns
    gj = []
    with open(out / "suppressed_crowns.csv", "w", newline="") as fs:  # crowns of trees removed from the map
        ws = csv.writer(fs)
        ws.writerow(["image", "time_utc", "segment", "score", "centroid_row", "centroid_col", "area_px", "edge",
                     "east_utm17n", "north_utm17n", "overlapped_tree_kept", "reason"])
        for c in m.caps:
            for cr in c.crowns:
                if cr["tree"] is None:
                    g = cam.ground(c.pose, c.H0, [cr["col"]], [cr["row"]])[0]
                    ws.writerow([c.name, _iso(c.t), c.line, cr["score"], round(cr["row"], 1), round(cr["col"], 1),
                                 cr["area_px"], cr["edge"], round(float(g[0]), 3), round(float(g[1]), 3),
                                 cr.get("suppressed_by"), cr.get("suppressed_reason", "overlap")])
    with open(out / "crowns.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "test_frame", "time_utc", "segment", "crown_id", "link_sources", "score", "centroid_row",
                    "centroid_col", "area_px", "area_m2", "edge", "east_utm17n", "north_utm17n", "lat", "lon",
                    "east_gps_only", "north_gps_only", "ndvi", "veg_frac", "sun_frac", "pri", "pri_reliable"])
        for c in m.caps:
            gsd = cam.gsd(c.H0, c.pose[3])
            pose0 = cam.initial_pose(c.gps[0], c.gps[1], c.yaw)
            for j, cr in enumerate(c.crowns):
                if cr["tree"] is None:
                    continue
                g = cam.ground(c.pose, c.H0, [cr["col"]], [cr["row"]])[0]
                g0 = cam.ground(pose0, c.H0, [cr["col"]], [cr["row"]])[0]
                lat, lon = _ll(m, g)
                w.writerow([c.name, c.name in m.test_frames, _iso(c.t), c.line, cr["tree"], cr["src"], cr["score"],
                            round(cr["row"], 1), round(cr["col"], 1), cr["area_px"], round(cr["area_px"] * gsd ** 2, 2),
                            cr["edge"], round(float(g[0]), 3), round(float(g[1]), 3), round(float(lat), 8),
                            round(float(lon), 8), round(float(g0[0]), 3), round(float(g0[1]), 3), round(cr["ndvi"], 4),
                            round(cr["veg_frac"], 3), round(cr["sun_frac"], 3),
                            None if cr["pri"] is None else round(cr["pri"], 5), cr["pri_reliable"]])
                gj.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[_poly_ll(m, crown_polygon(m, c.idx, j))]),
                               properties=dict(image=c.name, crown_id=int(cr["tree"]), score=cr["score"], edge=cr["edge"])))
    (out / "crowns.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=gj)))
    # trees
    tj, oj = [], []
    with open(out / "trees.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["crown_id", "sightings", "interior_sightings", "test_frame_sightings", "segments", "east_utm17n",
                    "north_utm17n", "lat", "lon", "spread_m", "max_deviation_m", "mean_score", "first_image",
                    "last_image", "images", "partial", "outline_area_m2", "ndvi", "ndvi_sd", "veg_frac", "sun_frac",
                    "pri", "pri_sd", "pri_sightings", "opportunities", "detection_ratio", "interior_spread_m",
                    "spread_per_radius", "scattered", "area_cv", "confident", "unconfident_reasons"])
        for tid in sorted(m.trees):
            t = m.trees[tid]
            obs = sorted(t.obs)
            xy = np.array([m.crown_ground(ci, j) for ci, j in obs])
            dev = np.linalg.norm(xy - pos[tid], axis=1)
            imgs = [m.caps[ci].name for ci, _ in obs]
            h = tree_health(m, t, cfg["min_sun_frac"])
            lat, lon = _ll(m, pos[tid])
            w.writerow([tid, len(obs), sum(not m.caps[ci].crowns[j]["edge"] for ci, j in obs),
                        sum(i in m.test_frames for i in imgs), len({m.caps[ci].line for ci, _ in obs}),
                        round(float(pos[tid][0]), 3), round(float(pos[tid][1]), 3), round(float(lat), 8),
                        round(float(lon), 8), round(float(np.sqrt((dev ** 2).mean())), 3), round(float(dev.max()), 3),
                        round(float(np.mean([m.caps[ci].crowns[j]["score"] for ci, j in obs])), 4), imgs[0], imgs[-1],
                        ";".join(imgs), partial[tid], round(fused[tid][1], 2), round(h["ndvi"], 4),
                        round(h["ndvi_sd"], 4), round(h["veg_frac"], 3), round(h["sun_frac"], 3),
                        None if h["pri"] is None else round(h["pri"], 5),
                        None if h["pri_sd"] is None else round(h["pri_sd"], 5), h["pri_sightings"],
                        q[tid]["opportunities"], round(q[tid]["detection_ratio"], 3),
                        None if np.isnan(q[tid]["interior_spread_m"]) else round(q[tid]["interior_spread_m"], 3),
                        None if np.isnan(q[tid]["spread_per_radius"]) else round(q[tid]["spread_per_radius"], 3),
                        q[tid]["scattered"],
                        None if np.isnan(q[tid]["area_cv"]) else round(q[tid]["area_cv"], 3), q[tid]["confident"],
                        q[tid]["reasons"]])
            props = dict(crown_id=tid, sightings=len(obs), partial=partial[tid], ndvi=round(h["ndvi"], 4),
                         pri=None if h["pri"] is None else round(h["pri"], 5), sun_frac=round(h["sun_frac"], 3),
                         area_m2=round(fused[tid][1], 2), confident=q[tid]["confident"],
                         detection_ratio=round(q[tid]["detection_ratio"], 3), unconfident_reasons=q[tid]["reasons"])
            tj.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[float(lon), float(lat)]),
                           properties=props))
            if fused[tid][0] is not None:
                oj.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=[_poly_ll(m, fused[tid][0])]),
                               properties=props))
    (out / "trees.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=tj)))
    (out / "tree_outlines.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=oj)))
    (out / "trees_confident.geojson").write_text(json.dumps(dict(
        type="FeatureCollection", features=[f for f in oj + tj if f["properties"]["confident"]])))
    # captures
    cj = []
    keys = ["read", "parse", "reflectance", "align", "composite", "detect", "clean", "indices", "xfeat", "match",
            "frontend_total", "critical_ms", "registration_wait_ms", "queue_wait", "verify_ms", "solve_ms", "links_ms", "assoc_ms", "absorb_ms", "cross_ms",
            "mapper_ms", "latency_ms"]
    with open(out / "captures.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "time_utc", "line", "gps_lat", "gps_lon", "gps_alt_m", "yaw_deg", "pitch_deg", "roll_deg",
                    "fitted_lat", "fitted_lon", "fitted_east", "fitted_north", "gps_east", "gps_north",
                    "correction_m",
                    "fitted_heading_deg", "heading_correction_deg", "scale", "H_m", "crowns",
                    "backlog", "partners", "partners_accepted", "mapping", "gate_reason", "gate_yaw_off_deg",
                    "gate_motion", "gate_step_m", "gate_motion_off_deg"] + keys)
        for c in m.caps:
            lat, lon = _ll(m, c.pose[:2])
            hd = float(np.degrees(c.pose[2]))
            row = [c.name, _iso(c.t), c.line, c.lat, c.lon, c.alt, round(c.yaw, 2), round(c.pitch, 2), round(c.roll, 2),
                   round(float(lat), 8), round(float(lon), 8), round(float(c.pose[0]), 3), round(float(c.pose[1]), 3),
                   round(float(c.gps[0]), 3), round(float(c.gps[1]), 3),
                   round(float(np.linalg.norm(c.pose[:2] - c.gps)), 3), round(hd, 2),
                   round(float((np.degrees(c.pose[2] - c.psi0) + 180) % 360 - 180), 2), round(float(c.pose[3]), 4),
                   round(float(c.pose[3] * c.H0), 2), len(c.crowns), c.backlog, c.timing.get("partners", 0),
                   c.timing.get("partners_accepted", 0), c.mapping]
            g = c.gate or {}
            row += [g.get("reason"), g.get("yaw_off_deg"), g.get("motion"), g.get("step_m"), g.get("motion_off_deg")]
            w.writerow(row + [None if c.timing.get(k) is None else round(c.timing[k], 1) for k in keys])
            fp = [_poly_ll(m, cam.footprint(c.pose, c.H0))]
            props = dict(image=c.name, line=c.line, time_utc=_iso(c.t), mapping=c.mapping,
                         correction_m=round(float(np.linalg.norm(c.pose[:2] - c.gps)), 2))
            cj.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[float(lon), float(lat)]),
                           properties=dict(props, kind="fitted position")))
            cj.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[c.lon, c.lat]),
                           properties=dict(props, kind="GPS tag")))
            cj.append(dict(type="Feature", geometry=dict(type="Polygon", coordinates=fp),
                           properties=dict(props, kind="footprint")))
    (out / "captures.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=cj)))
    # pairs
    pk = ["a", "b", "kind", "k", "matches", "accepted", "decision", "offset_m", "trial_median_px", "trial_obs",
          "link_source", "crown_links", "match_ms", "extract_ms"]
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pk, extrasaction="ignore")
        w.writeheader()
        w.writerows(m.pair_rows)
    # summary
    ns = np.array([len(t.obs) for t in m.trees.values()])
    cross = [p for p in m.pair_rows if p["kind"] == "cross"]
    cons = [p for p in m.pair_rows if p["kind"] == "consecutive"]
    summary = dict(
        captures=len(m.caps), crowns=int(sum(len(c.crowns) for c in m.caps)), ids=len(m.trees),
        dropped_trees=len(m.dropped),
        dropped_trees_by_reason={r: sum(d.get("reason", "overlap") == r for d in m.dropped)
                                 for r in sorted({d.get("reason", "overlap") for d in m.dropped})},
        suppressed_crowns=int(sum(cr["tree"] is None for c in m.caps for cr in c.crowns)),
        lines=len({c.line for c in m.caps}), links_found=m.links_found, links_used=m.links_used,
        sightings_per_id=dict(mean=round(float(ns.mean()), 2), max=int(ns.max()), once=int((ns == 1).sum())),
        partial_trees=int(sum(partial.values())),
        mapping_captures=int(sum(c.mapping for c in m.caps)),
        skipped_captures={r: sum(1 for x in m.skipped if x["reason"] == r) for r in sorted({x["reason"] for x in m.skipped})},
        localisation_only_captures={r: int(sum(not c.mapping and (c.gate or {}).get("reason") == r for c in m.caps))
                                    for r in sorted({(c.gate or {}).get("reason") for c in m.caps if not c.mapping})},
        confident_trees=int(sum(v["confident"] for v in q.values())),
        unconfident_reasons={r: int(sum(r in v["reasons"].split(";") for v in q.values()))
                             for r in ("partial", "few sightings", "low detection ratio")},
        confident_but_scattered=int(sum(v["confident"] and v["scattered"] for v in q.values())),
        fragments_absorbed=len(m.absorbed),
        fragments_absorbed_by_trigger={k: sum(a["trigger"] == k for a in m.absorbed)
                                       for k in sorted({a["trigger"] for a in m.absorbed})},
        consecutive_pairs=dict(total=len(cons), accepted=sum(p["accepted"] for p in cons),
                               fallback=sum(p["decision"] == "fallback" for p in cons)),
        cross_pairs=dict(total=len(cross), registered=sum(bool(p["accepted"]) for p in cross),
                         accepted_by_line_check=sum(p["decision"] == "accepted" for p in cross)),
        capture_correction_m=_stats([float(np.linalg.norm(c.pose[:2] - c.gps)) for c in m.caps]),
        capture_clock="sunlight sensor ms clock" if any(c.clock is not None for c in m.caps) else "EXIF time",
        cross_decisions=m.cross_decisions, loop_closures=m.closures,
        periodic_checks=m.periodic_events, line_done_events=m.line_done_events, **extra,
        camera=dict(fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, frame=[cam.W, cam.H], yaw_offset_deg=cam.yaw_offset,
                    canopy_plane_alt_m=cam.z_canopy, utm_zone=m.zone, mount_deg=list(m.cam3.mount_deg)),
        settings=cfg)
    (out / "calibration.json").write_text(json.dumps(summary, indent=1, default=float))
    timing = {k: _stats([c.timing.get(k) for c in m.caps]) for k in keys + ["solve_iters"]}
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    render_map(m, out / "map_final.png", fused=fused)
