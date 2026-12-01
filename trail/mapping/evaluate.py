"""Evaluate a replay run (numpy / OpenCV / pycocotools only, so it runs on the Orin too).

- Timing: per stage (median / p90 / max), latency from capture release to map update, backlog, dropped captures.
- Crowns: agreement with the offline detector's crowns (data/flights/<flight>/reference/crowns.json, from
  `trail predict`), greedy IoU >= 0.5.
- Map (label-free, the rules of scripts/compare_geo_runs.py; polygon overlaps on a 5 cm raster instead of shapely):
  wrong merges = same-ID crown pairs whose outlines do not overlap (intersection / smaller area < 0.3), cross-line
  (captures > 30 s apart, crown centres < 25 m) and within-line (consecutive captures); split IDs = share of IDs with
  another ID < 1.5 m; IDs left after merging IDs < 2 m apart; interior crowns linked to the previous capture.
Writes <run>/evaluation.md and evaluation.json.
"""
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..core.geometry import ll_to_utm

CELL = 0.05


def polygon_overlap(pa, pb):
    """(intersection, area a, area b) of two polygons (k, 2) in metres, on a CELL raster."""
    lo = np.minimum(pa.min(0), pb.min(0))
    hi = np.maximum(pa.max(0), pb.max(0))
    if (pa.max(0) < pb.min(0)).any() or (pb.max(0) < pa.min(0)).any():
        return 0.0, None, None
    W, H = (np.ceil((hi - lo) / CELL) + 2).astype(int)
    ma, mb = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    cv2.fillPoly(ma, [np.round((pa - lo) / CELL).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((pb - lo) / CELL).astype(np.int32)], 1)
    return float((ma & mb).sum()), float(ma.sum()), float(mb.sum())


def map_metrics(run, zone):
    rows = list(csv.DictReader(open(run / "crowns.csv")))
    trees = list(csv.DictReader(open(run / "trees.csv")))
    gj = json.load(open(run / "crowns.geojson"))
    T = {r["image"]: datetime.fromisoformat(r["time_utc"]).timestamp() for r in rows}
    names = sorted(T, key=T.get)
    by = {}
    for f in gj["features"]:
        ring = np.array(f["geometry"]["coordinates"][0], float)
        x, y = ll_to_utm(ring[:, 1], ring[:, 0], zone)
        p = np.column_stack([x, y])
        by.setdefault(f["properties"]["image"], []).append((int(f["properties"]["crown_id"]), p, f["properties"]["edge"]))
    ids_in = {n: {k for k, _, _ in by.get(n, [])} for n in names}
    conf_ids = {int(t["crown_id"]) for t in trees if t.get("confident", "True") == "True"}
    seq = names
    if (run / "captures.csv").exists():  # every capture in order; pairs touching a localisation-only one are skipped
        seq = [r["image"] for r in csv.DictReader(open(run / "captures.csv"))]
    linked = total = w_ok = w_bad = 0
    for a, b in zip(seq, seq[1:]):
        if a not in by or b not in by:
            continue
        for k, _, e in by.get(b, []):
            if not e:
                total += 1
                linked += k in ids_in[a]
        for ka, pa, _ in by.get(a, []):
            for kb, pb, _ in by.get(b, []):
                if ka == kb:
                    i, aa, ab = polygon_overlap(pa, pb)
                    if aa and i / min(aa, ab) >= 0.3:
                        w_ok += 1
                    else:
                        w_bad += 1
    cen = {n: np.mean([p.mean(0) for _, p, _ in by[n]], axis=0) for n in names if by.get(n)}
    same_ok = same_bad = dup = pairs = c_ok = c_bad = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if T[b] - T[a] < 30 or a not in cen or b not in cen or np.linalg.norm(cen[a] - cen[b]) > 25:
                continue
            pairs += 1
            for ka, pa, ea in by[a]:
                for kb, pb, eb in by[b]:
                    if ka == kb:
                        inter, aa, ab = polygon_overlap(pa, pb)
                        good = bool(aa and inter / min(aa, ab) >= 0.3)
                        same_ok += good
                        same_bad += not good
                        if ka in conf_ids:
                            c_ok += good
                            c_bad += not good
                    elif not (ea or eb):
                        inter, aa, ab = polygon_overlap(pa, pb)
                        if inter and inter / (aa + ab - inter) >= 0.5:
                            dup += 1
    ns = np.array([int(t["sightings"]) for t in trees])
    P = np.array([[float(t["east_utm17n"]), float(t["north_utm17n"])] for t in trees])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(D, 1e9)
    par = list(range(len(P)))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(D < 2.0, 1))):
        par[root(i)] = root(j)
    multi = [float(t["spread_m"]) for t in trees if int(t["sightings"]) > 1]
    cm = np.array([int(t["crown_id"]) in conf_ids for t in trees])
    conf = {}
    if cm.any() and "confident" in trees[0]:
        Dc = D[np.ix_(cm, cm)]
        conf = dict(confident=int(cm.sum()), confident_wrong_cross=round(c_bad / max(c_ok + c_bad, 1), 3),
                    confident_split_ids=round(float(np.mean(Dc.min(1) < 1.5)), 3) if cm.sum() > 1 else None,
                    confident_mean_sightings=round(float(ns[cm].mean()), 2))
    # overlapping trees in the final map (fused outlines): impossible for real crowns
    ov = {}
    p_out = run / "tree_outlines.geojson"
    if p_out.exists():
        polys = []
        for f in json.load(open(p_out))["features"]:
            ring = np.array(f["geometry"]["coordinates"][0], float)
            x, y = ll_to_utm(ring[:, 1], ring[:, 0], zone)
            polys.append((f["properties"]["crown_id"], np.column_stack([x, y])))
        cen = np.array([p.mean(0) for _, p in polys])
        n03 = n01 = 0
        involved = set()
        for i in range(len(polys)):
            for k in np.nonzero(np.linalg.norm(cen[i + 1:] - cen[i], axis=1) < 8.0)[0]:
                j = i + 1 + k
                inter, aa, ab = polygon_overlap(polys[i][1], polys[j][1])
                if inter:
                    iou = inter / (aa + ab - inter)
                    n01 += iou >= 0.1
                    if iou >= 0.3:
                        n03 += 1
                        involved |= {i, j}
        ov = dict(overlapping_pairs_iou03=n03, overlapping_pairs_iou01=n01,
                  trees_in_overlaps_iou03=round(len(involved) / max(len(polys), 1), 3))
    return dict(**ov, **conf, ids=len(trees), once=int((ns == 1).sum()), mean_sightings=round(float(ns.mean()), 2),
                max_sightings=int(ns.max()), several_lines=sum(int(t["segments"]) > 1 for t in trees),
                consecutive_linked=round(linked / max(total, 1), 3), cross_pairs=pairs, same_ok=same_ok,
                same_bad=same_bad, duplicates=dup, wrong_cross=round(same_bad / max(same_ok + same_bad, 1), 3),
                wrong_within=round(w_bad / max(w_ok + w_bad, 1), 3), split_ids=round(float(np.mean(D.min(1) < 1.5)), 3),
                ids_after_merging_2m=len({root(i) for i in range(len(P))}),
                median_spread_m=round(float(np.median(multi)), 3) if multi else None)


def crown_agreement(run, ref_p):
    if not (run / "masks.json").exists() or ref_p is None or not ref_p.exists():
        return None
    from pycocotools import mask as mu
    ours, ref = json.loads((run / "masks.json").read_text()), json.loads(ref_p.read_text())
    ours = {k: v for k, v in ours.items() if k in ref}  # the reference holds this flight's captures only
    if not ours:
        return None
    tp = n_dt = n_gt = 0
    ious = []
    for name, dts in ours.items():
        gts = ref.get(name, [])
        n_dt, n_gt = n_dt + len(dts), n_gt + len(gts)
        if not dts or not gts:
            continue
        d = [dict(size=x["size"], counts=x["counts"].encode()) for x in dts]
        g = [dict(size=x["size"], counts=x["counts"].encode()) for x in gts]
        iou = mu.iou(d, g, [0] * len(g))
        free = np.ones(len(g), bool)
        for k in range(len(d)):
            c = np.where(free & (iou[k] >= 0.5))[0]
            if len(c):
                j = c[np.argmax(iou[k, c])]
                free[j] = False
                tp += 1
                ious.append(float(iou[k, j]))
    p, r = tp / max(n_dt, 1), tp / max(n_gt, 1)
    return dict(captures=len(ours), crowns=n_dt, reference_crowns=n_gt, precision=round(p, 4), recall=round(r, 4),
                F1=round(2 * p * r / max(p + r, 1e-9), 4), median_iou=round(float(np.median(ious)), 4) if ious else None)


def tegra(path):
    """tegrastats log (Jetson): board power while the GPU is busy (GR3D >= 50%) and its peak, GPU load, temperature,
    RAM."""
    if not path.exists():
        return None
    rows = []
    for ln in path.read_text().splitlines():
        p = re.search(r"VDD_IN (\d+)mW", ln)
        g = re.search(r"GR3D_FREQ (\d+)%", ln)
        r = re.search(r"RAM (\d+)/(\d+)MB", ln)
        temps = [float(t) for t in re.findall(r"(?:gpu|tj)@([\d.]+)C", ln)]
        if p and g:
            rows.append((int(p.group(1)) / 1000, int(g.group(1)), max(temps, default=0), int(r.group(1)) if r else 0))
    if not rows:
        return None
    busy = [x for x in rows if x[1] >= 50] or rows
    return dict(power_busy_W=round(sum(x[0] for x in busy) / len(busy), 2), power_peak_W=max(x[0] for x in rows),
                gpu_busy_share=round(len([x for x in rows if x[1] >= 50]) / len(rows), 3),
                gpu_mean_pct=round(sum(x[1] for x in rows) / len(rows), 1), temp_peak_C=max(x[2] for x in rows),
                ram_peak_MB=max(x[3] for x in rows), samples=len(rows))


def queue_metrics(run):
    """Registrations waiting in the front-end's queue (from messages.pkl).
    Cross-line: delay = time from the front-end finishing capture b's own work to the registration being sent;
    'captures late' = captures the front-end processed in between. Consecutive (queued since 2026-11-24 evening): time
    from the capture's own work to its message being sent (its consecutive registrations done). Line ends: time from a
    line's last capture to its line_done message (its loop closures decided). Periodic checks (calibration.json): how
    far past the check time (capture time) the newest capture was when it was decided."""
    import bisect
    import pickle
    p = run / "messages.pkl"
    if not p.exists():
        return None
    msgs = pickle.load(open(p, "rb"))
    caps = [m for m in msgs if m["kind"] == "capture"]
    proc = {m["name"]: m.get("t_processed", m["t_done"]) for m in caps}
    t_proc = sorted(proc.values())
    k_of = {n: bisect.bisect_right(t_proc, t) - 1 for n, t in proc.items()}

    def processed_by(t):  # index of the last capture the front-end had processed at wall time t
        return bisect.bisect_right(t_proc, t) - 1
    line_last, q, cons_wait = {}, [], []
    delays, late, line_wait, line_late = [], [], [], []
    for m in msgs:
        if m["kind"] == "capture":
            line_last[m["line"]] = m["name"]
            q.append(m.get("deferred_queue", 0))
            cons_wait.append(m["t_done"] - proc[m["name"]])
        elif m["kind"] == "pair" and m.get("t_done") is not None:
            delays.append(m["t_done"] - proc[m["b"]])
            late.append(processed_by(m["t_done"]) - k_of[m["b"]])
        elif m["kind"] == "line_done" and m["line"] in line_last:
            name = line_last[m["line"]]
            line_wait.append(m["t_done"] - proc[name])
            line_late.append(processed_by(m["t_done"]) - k_of[name])
    if not delays:
        return None
    d, la, cw = np.array(delays), np.array(late), np.array(cons_wait)

    def st(x):
        return dict(median=round(float(np.median(x)), 3), p90=round(float(np.percentile(x, 90)), 3),
                    max=round(float(x.max()), 3))
    out = dict(pairs=len(d), delay_s=st(d), done_before_next_capture=round(float(np.mean(la == 0)), 3),
               captures_late_max=int(la.max()), queue_len=dict(median=float(np.median(q)), max=int(max(q)) if q else 0),
               consecutive_queued=any("t_processed" in m for m in caps) and any(x > 0.05 for x in cw),
               capture_message_wait_s=st(cw))
    if line_wait:
        w = np.array(line_wait)
        out["line_done"] = dict(lines=len(w), wait_after_last_capture_s=dict(
            median=round(float(np.median(w)), 3), max=round(float(w.max()), 3)),
            captures_into_next_line_max=int(max(line_late)))
    cal = run / "calibration.json"
    if cal.exists():
        pc = json.loads(cal.read_text()).get("periodic_checks") or []
        if pc:
            lag = np.array([e["newest_t"] - e["t"] for e in pc])
            out["periodic"] = dict(checks=len(pc), past_check_time_s=st(lag))
    return out


def evaluate(run, reference=None):
    """Write <run>/evaluation.{md,json}. reference: the flight's reference folder (crowns.json from `trail predict`,
    optional)."""
    run = Path(run)
    cal = json.loads((run / "calibration.json").read_text())
    timing = json.loads((run / "timing.json").read_text())
    info = json.loads((run / "run_info.json").read_text()) if (run / "run_info.json").exists() else {}
    flight = info.get("flight") or cal.get("flight_dir") or ""

    def ref(name):
        p = Path(reference) / name if reference else None
        return p if p is not None and p.exists() else None
    res = dict(map=map_metrics(run, cal["camera"]["utm_zone"]), crowns_vs_offline=crown_agreement(run, ref("crowns.json")),
               timing=timing, summary={k: cal.get(k) for k in ("captures", "crowns", "ids", "lines", "consecutive_pairs",
                                                               "cross_pairs", "capture_correction_m",
                                                               "online_vs_final_shift_m", "final_ms", "partial_trees",
                                                               "dropped_trees", "suppressed_crowns",
                                                               "mapping_captures", "localisation_only_captures",
                                                               "skipped_captures",
                                                               "confident_trees", "unconfident_reasons",
                                                               "fragments_absorbed", "fragments_absorbed_by_trigger",
                                                               "confident_but_scattered")},
               run=info, tegrastats=tegra(run / "tegrastats.log"), queue=queue_metrics(run),
               mount_deg=cal.get("camera", {}).get("mount_deg"), loop_closures=len(cal.get("loop_closures", [])),
               edge_only_removed=sum(c.get("edge_only_dropped", 0) for c in cal.get("loop_closures", [])),
               dropped_trees_by_reason=cal.get("dropped_trees_by_reason"))
    base = {}
    (run / "evaluation.json").write_text(json.dumps(res, indent=1, default=str))
    m, s = res["map"], res["summary"]
    md = [f"# Evaluation: {run.name} (flight {Path(flight).name.replace('flight_', '')})", ""]
    if info:
        md += [f"- Device: {info['device'].get('gpu')} ({info['device'].get('machine')}, torch {info['device'].get('torch')}"
               f"{', ' + info['device']['l4t'] if 'l4t' in info['device'] else ''})",
               f"- Replay: {info['processed']} of {info['captures']} captures processed, {len(info['dropped'])} dropped; "
               f"flight {info['flight_s']} s, replay {info['replay_wall_s']} s at speed {info['settings']['speed']}; "
               f"pairs left to match at the end {info['deferred_left_at_end']} ({info['deferred_after_end_s']} s); "
               f"mapper finish {info.get('mapper_finish_s')} s",
               f"- Memory: system RAM peak {info['memory']['system_ram_used_peak_MB']} of "
               f"{info['memory']['system_ram_total_MB']} MB (start {info['memory']['system_ram_used_start_MB']}), "
               f"torch reserved {info['memory']['torch_reserved_peak_MB']} MB, swap peak {info['memory']['swap_used_peak_MB']} MB"]
    if res["tegrastats"]:
        t = res["tegrastats"]
        md.append(f"- tegrastats: board power {t['power_busy_W']} W while the GPU is busy (peak {t['power_peak_W']} W), "
                  f"GPU busy {t['gpu_busy_share']:.0%} of the time (mean load {t['gpu_mean_pct']}%), peak "
                  f"{t['temp_peak_C']} C, RAM peak {t['ram_peak_MB']} MB")
    md.append("")
    md += ["## Timing per capture (ms)", "", "| Stage | Median | p90 | Max |", "|---|---|---|---|"]
    for k, v in timing.items():
        if v:
            md.append(f"| {k} | {v['median']} | {v['p90']} | {v['max']} |")
    qm = res["queue"]
    if qm:
        cw = qm["capture_message_wait_s"]
        md += ["", "## Pair matching waiting in the queue", "",
               f"- Consecutive pairs {'queued' if qm['consecutive_queued'] else 'inline'}: capture messages "
               f"sent to the mapper {cw['median']} s after the capture's own work (median; p90 {cw['p90']} s, max "
               f"{cw['max']} s)",
               f"- {qm['pairs']} cross-line pairs; delay from the front-end finishing the newer capture to the "
               f"matching: median {qm['delay_s']['median']} s, p90 {qm['delay_s']['p90']} s, max "
               f"{qm['delay_s']['max']} s",
               f"- Done before the next capture arrived: {qm['done_before_next_capture']:.0%}; at most "
               f"{qm['captures_late_max']} captures late; queue length (consecutive + cross-line) median "
               f"{qm['queue_len']['median']}, max {qm['queue_len']['max']}"]
        if qm.get("periodic"):
            pe = qm["periodic"]
            md.append(f"- Periodic loop-closure checks ({pe['checks']}): decided when the newest capture was "
                      f"{pe['past_check_time_s']['median']} s past the check time (median; p90 "
                      f"{pe['past_check_time_s']['p90']} s, max {pe['past_check_time_s']['max']} s of flight)")
        if qm.get("line_done"):
            ld = qm["line_done"]
            md.append(f"- Line ends ({ld['lines']}): loop closures decided {ld['wait_after_last_capture_s']['median']} s "
                      f"after the line's last capture (median; max {ld['wait_after_last_capture_s']['max']} s; includes "
                      f"waiting for the capture that shows the line has ended), at most "
                      f"{ld['captures_into_next_line_max']} captures into the next line (0 = no queue delay)")
    md += ["", "## Crowns vs the offline detector (`trail predict`)", ""]
    a = res["crowns_vs_offline"]
    md.append("not available" if a is None else
              f"{a['crowns']} crowns vs {a['reference_crowns']} offline: P {a['precision']}, R {a['recall']}, "
              f"F1 {a['F1']}, median IoU {a['median_iou']}")
    md += ["", "## Map", "",
           f"- {s['captures']} captures, {s['lines']} lines, {s['crowns']} crown sightings -> {s['ids']} tree IDs "
           f"({s['partial_trees']} seen only cut by the frame edge); trees removed from the map: {s.get('dropped_trees')} "
           f"({s.get('suppressed_crowns')} crowns now unassigned)",
           f"- Consecutive pairs: {s['consecutive_pairs']}; cross-line pairs: {s['cross_pairs']}",
           *([f"- Transect gate: {s['mapping_captures']} captures mapped, localisation only: "
              f"{s['localisation_only_captures']}"] if s.get("localisation_only_captures") else []),
           *([f"- Off-transect captures skipped (no pose; pose graph cut at line changes): "
              f"{sum(s['skipped_captures'].values())} {s['skipped_captures']}"] if s.get("skipped_captures") else []),
           *([f"- Confident trees: {s['confident_trees']} of {s['ids']} (unconfident reasons, a tree can have several: "
              f"{s['unconfident_reasons']}); confident trees only: wrong merges cross-line "
              f"{m.get('confident_wrong_cross', 0):.1%}, split IDs {m.get('confident_split_ids') or 0:.0%}, mean sightings "
              f"{m.get('confident_mean_sightings')}"] if s.get("confident_trees") is not None else []),
           *([f"- Fragments absorbed online into confident trees: {s['fragments_absorbed']} "
              f"({s.get('fragments_absorbed_by_trigger')}); confident but scattered (spread > "
              f"{s.get('settings', {}).get('conf_max_spread_frac', 0.75)} x crown radius): "
              f"{s.get('confident_but_scattered')}"] if s.get("fragments_absorbed") is not None else []),
           f"- Loop closures: {res['loop_closures']}; edge-only unconfident trees removed at closures: "
           f"{res['edge_only_removed']}; trees removed by reason: {res['dropped_trees_by_reason']}",
           f"- Camera mount (yaw, pitch, roll deg): {res['mount_deg']}",
           f"- Capture correction (fitted - GPS, m): {s['capture_correction_m']}",
           f"- Tree positions, online map vs final adjustment (m): {s['online_vs_final_shift_m']}; final step "
           f"{s['final_ms']} ms",
           f"- Overlapping trees in the final map (fused outlines): {m.get('overlapping_pairs_iou03')} pairs with IoU >= 0.3 "
           f"({m.get('trees_in_overlaps_iou03', 0):.1%} of trees), {m.get('overlapping_pairs_iou01')} pairs >= 0.1", "",
           "| Run | IDs | Seen once | Mean sightings | Interior crowns linked to previous | Wrong merges, cross-line | "
           "Wrong merges, within-line | Split IDs (< 1.5 m) | IDs after merging < 2 m |",
           "|---|---|---|---|---|---|---|---|---|",
           f"| this run | {m['ids']} | {m['once']} | {m['mean_sightings']} | {m['consecutive_linked']:.0%} | "
           f"{m['wrong_cross']:.1%} | {m['wrong_within']:.1%} | {m['split_ids']:.0%} | {m['ids_after_merging_2m']} |"]
    for label, b in base.items():
        md.append(f"| {label} (offline) | {b.get('ids', '')} | {b.get('once', '')} | {b.get('mean_sightings', '')} | "
                  f"{b.get('consecutive_linked', '')} | {b.get('wrong_cross', '')} | {b.get('wrong_within', '')} | "
                  f"{b.get('split_ids', '')} | {b.get('ids_after_merging_2m', '')} |")
    (run / "evaluation.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res
