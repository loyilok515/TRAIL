"""Runtime of a replay, per process, and whether any backlog builds up (python -m trail runtime; also written at the
end of every replay).

    -> <run>/runtime/runtime.md, runtime.json (+ runtime.png with matplotlib)

Reads the run's own records (run.replay): runtime/frontend_events.json, mapper_events.json, samples.json,
run_info.json, and if present tegrastats.log (Jetson). numpy only; the figure needs matplotlib and is skipped
without it.

Definitions (wall-clock time, seconds after the first capture's release):
- Pass: a run of captures on the transects (crowns detected). Transition: a run of captures off them (turns, transit,
  return home: localisation only, no detection). A segment runs from its first capture's release to the next
  segment's first release.
- Busy share: the share of a time span a process spent working. Front-end: its capture processing and pair matching
  (it waits for captures otherwise). Mapper: handling messages (it waits on its queue otherwise).
- Backlogs (sampled every 0.25 s): captures waiting for the front-end, pairs waiting in the front-end's matching
  queue, messages waiting in the mapper's queue.
- Latency: a capture's release to the end of the mapper's handling of it (its trees are in the map).
- Cleared: a backlog was empty at least once during the transition.
"""
import json
from pathlib import Path

import numpy as np

# reference categorical palette (dataviz skill, light surface), fixed order; neutral inks
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#efefef"


def q(v, nd=1):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), nd), p90=round(float(np.percentile(v, 90)), nd),
                max=round(float(v.max()), nd), total_s=round(float(v.sum()) / 1000, 2))


def busy(iv, a, b):
    """Seconds of intervals iv (k, 2) inside [a, b)."""
    if not len(iv):
        return 0.0
    return float(np.clip(np.minimum(iv[:, 1], b) - np.maximum(iv[:, 0], a), 0, None).sum())


def fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return None
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def load(run):
    run = Path(run)
    rt = run / "runtime"
    fe = json.loads((rt / "frontend_events.json").read_text())
    mp = json.loads((rt / "mapper_events.json").read_text())
    smp = json.loads((rt / "samples.json").read_text()) if (rt / "samples.json").exists() else []
    info = json.loads((run / "run_info.json").read_text()) if (run / "run_info.json").exists() else {}
    return fe, mp, smp, info


def segments(caps, t_end):
    """Passes (on the transects) and transitions (off them) from the captures in release order."""
    out = []
    for c in caps:
        if out and out[-1]["mapping"] == c["mapping"]:
            out[-1]["caps"].append(c)
        else:
            out.append(dict(mapping=c["mapping"], caps=[c]))
    for s in out:
        s["start"] = s["caps"][0]["rel"]
    for k, s in enumerate(out):
        s["end"] = out[k + 1]["start"] if k + 1 < len(out) else t_end
        s["kind"] = "pass" if s["mapping"] else "transition"
    return out


def analyse(run, write=True):
    run = Path(run)
    fe, mp, smp, info = load(run)
    T0 = fe["t_first_release"]
    speed = float(info.get("speed") or info.get("settings", {}).get("speed") or 1.0)
    fev = fe["events"]
    caps = [dict(e, rel=e["t_release"] - T0) for e in fev if e["kind"] == "capture"]
    caps.sort(key=lambda c: c["rel"])
    post_by = {e["name"]: e for e in fe.get("post_events", [])}  # CPU worker (post) stage times, by capture
    for c in caps:
        for k in ("clean", "indices", "save"):
            if k not in c and k in post_by.get(c["name"], {}):
                c[k] = post_by[c["name"]][k]
    mcap = {e["name"]: e for e in mp["events"] if e["kind"] == "capture"}
    for c in caps:
        m = mcap.get(c["name"])
        c["map_done"] = (m["t1"] - T0) if m else None
        c["latency_s"] = (m["t1"] - c["t_release"]) if m else None
    rel_int = np.diff([c["rel"] for c in caps])
    interval = float(np.median(rel_int)) if len(rel_int) else 1.0
    t_last_rel = caps[-1]["rel"]
    t_end = t_last_rel + interval
    fe_iv = np.array([[e["t0"] - T0, e["t1"] - T0] for e in fev])
    workers = bool(fe.get("cpu_worker"))
    prep_iv = np.array([[e["t0"] - T0, e["t1"] - T0] for e in fe.get("prep_events", [])]).reshape(-1, 2)
    post_iv = np.array([[e["t0"] - T0, e["t1"] - T0] for e in fe.get("post_events", [])]).reshape(-1, 2)
    mp_iv = np.array([[e["t0"] - T0, e["t1"] - T0] for e in mp["events"]])
    S = {k: np.array([r[k] if r[k] is not None else np.nan for r in smp], float)
         for k in (smp[0] if smp else {}) if k != "t"}
    St = np.array([r["t"] - T0 for r in smp]) if smp else np.zeros(0)

    def at(key, t):  # sampled value just before t
        if not len(St):
            return None
        i = int(np.searchsorted(St, t, side="right")) - 1
        return None if i < 0 or np.isnan(S[key][i]) else int(S[key][i])

    def span(key, a, b, f):
        sel = (St >= a) & (St < b)
        v = S[key][sel] if len(St) else np.zeros(0)
        v = v[np.isfinite(v)]
        return int(f(v)) if len(v) else None

    # ---- segments: backlog per pass and per transition --------------------------------------------------------------
    segs = segments(caps, t_end)
    seg_rows = []
    for s in segs:
        a, b = s["start"], s["end"]
        d = max(b - a, 1e-9)
        lat = [c["latency_s"] for c in s["caps"] if c["latency_s"] is not None]
        row = dict(kind=s["kind"], lines=sorted({c["line"] for c in s["caps"]}), captures=len(s["caps"]),
                   start_s=round(a, 1), duration_s=round(b - a, 1),
                   frontend_busy=round(busy(fe_iv, a, b) / d, 3), mapper_busy=round(busy(mp_iv, a, b) / d, 3),
                   latency_s=dict(median=round(float(np.median(lat)), 2), max=round(float(np.max(lat)), 2)) if lat else None)
        for key, lab in (("in_q", "captures_waiting"), ("fe_queue", "frontend_queue"), ("mapper_inbox", "mapper_inbox")):
            if key in S:
                row[lab] = dict(at_start=at(key, a), max=span(key, a, b, np.max), min=span(key, a, b, np.min),
                                at_end=at(key, b))
        seg_rows.append(row)
    trans = [r for r in seg_rows if r["kind"] == "transition" and 0 < r["start_s"] < t_last_rel]  # between passes
    cleared = dict(transitions=len(trans))
    for lab in ("captures_waiting", "frontend_queue", "mapper_inbox"):
        if trans and lab in trans[0]:
            cleared[lab] = sum(1 for r in trans if r[lab]["min"] == 0)
    passes = [r for r in seg_rows if r["kind"] == "pass"]
    trend = {}
    for lab in ("frontend_queue", "mapper_inbox"):
        if passes and lab in passes[0]:
            ys = [r[lab]["at_end"] for r in passes]
            trend[f"{lab}_at_pass_end_per_pass"] = None if fit_slope(range(len(ys)), ys) is None else round(fit_slope(range(len(ys)), ys), 2)
    lat_pass = [r["latency_s"]["max"] if r["latency_s"] else np.nan for r in passes]
    s_ = fit_slope(range(len(lat_pass)), lat_pass)
    trend["max_latency_per_pass_s"] = None if s_ is None else round(s_, 3)

    # ---- utilisation -----------------------------------------------------------------------------------------------
    on = [(s["start"], s["end"]) for s in segs if s["mapping"]]
    off = [(s["start"], s["end"]) for s in segs if not s["mapping"]]

    def share(iv, spans):
        tot = sum(b - a for a, b in spans)
        return round(sum(busy(iv, a, b) for a, b in spans) / tot, 3) if tot > 0 else None
    win = max(10.0 / speed, 2.0)
    edges = np.arange(0, t_end + win, win)

    def peak(iv):
        return round(max((busy(iv, a, a + win) / win for a in edges[:-1]), default=0.0), 3)
    util = dict(
        frontend=dict(flight=share(fe_iv, [(0, t_end)]), passes=share(fe_iv, on), transitions=share(fe_iv, off),
                      busiest_window=peak(fe_iv)),
        prep=dict(flight=share(prep_iv, [(0, t_end)]), passes=share(prep_iv, on), transitions=share(prep_iv, off),
                  busiest_window=peak(prep_iv)) if workers else None,
        post=dict(flight=share(post_iv, [(0, t_end)]), passes=share(post_iv, on), transitions=share(post_iv, off),
                  busiest_window=peak(post_iv)) if workers else None,
        mapper=dict(flight=share(mp_iv, [(0, t_end)]), passes=share(mp_iv, on), transitions=share(mp_iv, off),
                    busiest_window=peak(mp_iv),
                    cpu_per_wall=round(sum(e["cpu_ms"] for e in mp["events"]) / max(sum(e["ms"] for e in mp["events"]), 1e-9), 2)),
        window_s=round(win, 1))

    # ---- stages ----------------------------------------------------------------------------------------------------
    def pick(evs, key):
        return [e.get(key) for e in evs]
    on_c = [c for c in caps if c["mapping"]]
    off_c = [c for c in caps if not c["mapping"]]
    pre = lambda e: sum(e.get(k, 0) for k in ("parse", "reflectance", "align", "composite"))  # noqa: E731
    own = lambda e: sum(e.get(k, 0) for k in ("parse", "reflectance", "align", "composite", "xfeat", "detect", "clean",  # noqa: E731
                                              "indices", "candidates", "save"))
    wall = lambda e: (e["t1"] - e["t0"]) * 1000  # noqa: E731
    pairs_c = [e for e in fev if e["kind"] == "consecutive"]
    pairs_x = [e for e in fev if e["kind"] == "cross"]
    fe_stages = {
        "read (camera thread)": (q(pick(on_c, "read")), q(pick(off_c, "read"))),
        "preprocessing (parse, reflectance, align, composite)": (q([pre(e) for e in on_c]), q([pre(e) for e in off_c])),
        "XFeat features": (q(pick(on_c, "xfeat")), q(pick(off_c, "xfeat"))),
        "crown detection (network)": (q(pick(on_c, "detect")), None),
        "overlap removal + NDVI / PRI": (q([e.get("clean", 0) + e.get("indices", 0) for e in on_c]), None),
        "saving frame / masks": (q(pick(on_c, "save")), q(pick(off_c, "save"))),
        "cross-line candidate search": (q(pick(on_c, "candidates_ms"), 2), q(pick(off_c, "candidates_ms"), 2)),
        "own work, all stages": (q([own(e) for e in on_c]), q([own(e) for e in off_c])),
        "main-thread step (wall)" if workers else "whole capture step (wall)":
            (q([wall(e) for e in on_c]), q([wall(e) for e in off_c])),
    }
    fe_pairs = {
        "consecutive: feature extraction of the turned capture": q(pick(pairs_c, "extract_ms")),
        "consecutive: matching (GPU)": q(pick(pairs_c, "match_ms")),
        "consecutive: whole step (wall)": q([wall(e) for e in pairs_c]),
        "cross-line: feature extraction of the turned capture": q(pick(pairs_x, "extract_ms")),
        "cross-line: matching (GPU)": q(pick(pairs_x, "match_ms")),
        "cross-line: whole step (wall)": q([wall(e) for e in pairs_x]),
        "matches per pair": q([e["matches"] for e in pairs_c + pairs_x], 0),
        "recording messages / matches to disk": q([e.get("record_ms") for e in fev], 2),
    }
    mev = mp["events"]
    mc = [e for e in mev if e["kind"] == "capture"]
    mpair = [e for e in mev if e["kind"] == "pair"]
    mline = [e for e in mev if e["kind"] == "line_done"]
    mapper_stages = {
        "capture message (wall)": q(pick(mc, "ms")),
        "  3D pair checks (consecutive partners)": q(pick(mc, "verify_ms")),
        "  window bundle adjustment": q(pick(mc, "solve_ms")),
        "  crown links": q(pick(mc, "links_ms")),
        "  association + tree points": q(pick(mc, "assoc_ms")),
        "  loop-closure checks inside it": q([e.get("cross_ms") for e in mc if e.get("cross_ms")]),
        "cross-line pair message (3D check; wall)": q(pick(mpair, "ms")),
        "line-end message (loop closures; wall)": q(pick(mline, "ms")),
        "loop-closure check with pending pairs": q([c["ms"] for c in mp["closures"]]),
        "  full bundle adjustments in it": q([c["full_ba_ms"] for c in mp["closures"] if c["full_ba_runs"]]),
    }
    st = mp.get("stage_ms", {})
    for k, lab in (("full_ba_ms", "full bundle adjustment (each)"), ("surface_ms", "canopy surface rebuild"),
                   ("trees_ms", "tree points update")):
        if st.get(k):
            mapper_stages[lab] = q(st[k])

    # ---- latency, end of flight ------------------------------------------------------------------------------------
    lat_all = [c["latency_s"] for c in caps if c["latency_s"] is not None]
    lat = dict(all=q([x * 1000 for x in lat_all]), passes=q([c["latency_s"] * 1000 for c in on_c if c["latency_s"] is not None]),
               transitions=q([c["latency_s"] * 1000 for c in off_c if c["latency_s"] is not None]))
    last_msg = max(e["t1"] for e in mev) - T0
    end = dict(last_release_s=round(t_last_rel, 1),
               frontend_queue_at_last_capture=fe.get("queue_left_at_last_capture"),
               frontend_drained_after_s=round(fe["t_drained"] - T0 - t_last_rel, 2),
               mapper_last_message_after_s=round(last_msg - t_last_rel, 2),
               final_map_s=round(mp["finish"]["ms"] / 1000, 1))

    # ---- growth with the flight ------------------------------------------------------------------------------------
    idx = np.arange(len(mc))
    per_cap = np.array([e["ms"] - (e.get("cross_ms") or 0) for e in mc])
    third = max(len(mc) // 3, 1)
    cl = [c for c in mp["closures"] if c["full_ba_runs"]]
    growth = dict(
        mapper_capture_ms_without_closures=dict(
            first_third_median=round(float(np.median(per_cap[:third])), 1),
            last_third_median=round(float(np.median(per_cap[-third:])), 1),
            slope_ms_per_100_captures=round((fit_slope(idx, per_cap) or 0) * 100, 2)),
        candidate_search_ms=dict(
            slope_ms_per_100_captures=round((fit_slope(range(len(caps)), [c.get("candidates_ms", 0) for c in caps]) or 0) * 100, 3),
            last_capture_ms=caps[-1].get("candidates_ms")),
        mapper_stage_ms_first_vs_last_third={
            k: [round(float(np.median([e.get(k, 0) for e in mc[:third]])), 1),
                round(float(np.median([e.get(k, 0) for e in mc[-third:]])), 1)]
            for k in ("verify_ms", "solve_ms", "links_ms", "assoc_ms")},
        closure_check_ms=None,
        memory=None)
    if len(cl) >= 3:
        x = np.array([c["caps"] for c in cl], float)
        y = np.array([c["ms"] for c in cl], float)
        k = np.polyfit(np.log(x), np.log(np.maximum(y, 1e-3)), 1)
        growth["closure_check_ms"] = dict(
            checks=len(cl), at_captures=[int(v) for v in x], ms=[round(float(v), 1) for v in y],
            power_law_exponent=round(float(k[0]), 2),
            projected_ms={n: round(float(np.exp(k[1]) * n ** k[0]), 0) for n in (500, 1000, 2000)})
    if len(St):
        n_at = np.interp(St, [c["rel"] for c in caps], np.arange(len(caps)))
        mem = {}
        for key in ("fe_rss_mb", "mapper_rss_mb", "ram_used_mb"):
            if key in S and np.isfinite(S[key]).sum() > 3:
                ok = np.isfinite(S[key]) & (St <= t_last_rel)
                sl = fit_slope(n_at[ok], S[key][ok])
                mem[key] = dict(peak=round(float(np.nanmax(S[key])), 0),
                                mb_per_100_captures=None if sl is None else round(sl * 100, 1))
        growth["memory"] = mem
    tegra = None
    if (run / "tegrastats.log").exists():
        try:
            from .evaluate import tegra as tegra_fn
            tegra = tegra_fn(run / "tegrastats.log")
        except Exception:  # noqa: BLE001
            tegra = None

    kf = [c for c in caps if c.get("keyframe", True)]
    keyframes = dict(keyframes=len(kf), captures=len(caps), share=round(len(kf) / max(len(caps), 1), 3),
                     cross_pairs=len(pairs_x), cross_pairs_per_keyframe=round(len(pairs_x) / max(len(kf), 1), 2),
                     consecutive_pairs=len(pairs_c), feature_store=fe.get("feature_store"),
                     scale=(info.get("settings") or {}).get("scale", (info.get("live3d") or {}).get("scale", 1.0)),
                     cpu_worker=workers)
    res = dict(run=str(run), flight=info.get("flight"), speed=speed, device=info.get("device"), keyframes=keyframes,
               captures=len(caps), capture_interval_s=round(interval, 3), utilisation=util, segments=seg_rows,
               cleared_in_transitions=cleared, trend=trend, latency_ms=lat, end_of_flight=end,
               frontend_capture_ms={k: dict(passes=v[0], transitions=v[1]) for k, v in fe_stages.items()},
               frontend_pair_ms=fe_pairs, mapper_ms=mapper_stages, growth=growth, tegrastats=tegra,
               memory=info.get("memory"))
    res["verdict"] = verdict(res)
    if write:
        (run / "runtime" / "runtime.json").write_text(json.dumps(res, indent=1, default=float))
        (run / "runtime" / "runtime.md").write_text(markdown(res))
        try:
            plot(run / "runtime" / "runtime.png", caps, segs, fe_iv, mp_iv, St, S, mp["closures"], T0, win, info,
                 np.vstack([prep_iv, post_iv]) if workers else None)
        except ImportError:
            pass
    return res


def verdict(r):
    """Plain-language findings: does any backlog build up, and what limits a larger field."""
    out = []
    c = r["cleared_in_transitions"]
    n = c.get("transitions", 0)
    if n:
        parts = [f"{lab.replace('_', ' ')} {c[lab]}/{n}" for lab in ("frontend_queue", "mapper_inbox", "captures_waiting") if lab in c]
        ok = all(c.get(lab, n) == n for lab in ("frontend_queue", "mapper_inbox", "captures_waiting"))
        out.append(("Backlog clears in every transition between passes" if ok else "Backlog does NOT clear in every transition")
                   + f" (transitions where the queue was empty at least once: {', '.join(parts)}).")
    t = r["trend"]
    grow = [k for k in ("frontend_queue_at_pass_end_per_pass", "mapper_inbox_at_pass_end_per_pass")
            if t.get(k) is not None and t[k] > 0.5]
    if grow:
        out.append("Backlog at pass ends grows from pass to pass: " + ", ".join(f"{k} +{t[k]}" for k in grow) + ".")
    else:
        out.append("No growth of the backlog at pass ends from pass to pass "
                   f"(slopes: front-end queue {t.get('frontend_queue_at_pass_end_per_pass')}, "
                   f"mapper queue {t.get('mapper_inbox_at_pass_end_per_pass')} per pass).")
    u = r["utilisation"]
    for p in ("frontend", "mapper"):
        if u[p]["passes"] is not None and u[p]["passes"] > 0.9:
            out.append(f"The {p} is saturated on the passes ({u[p]['passes']:.0%} busy).")
    e = r["end_of_flight"]
    out.append(f"After the last capture: front-end queue empty after {e['frontend_drained_after_s']} s, mapper "
               f"caught up after {e['mapper_last_message_after_s']} s, final map {e['final_map_s']} s.")
    g = r["growth"]
    if g.get("closure_check_ms"):
        cc = g["closure_check_ms"]
        out.append(f"Loop-closure checks grow with the flight (time ~ captures^{cc['power_law_exponent']}); projected "
                   + ", ".join(f"{v / 1000:.1f} s at {k} captures" for k, v in cc["projected_ms"].items()) + ".")
    return out


def _fmt(d, keys=("median", "p90", "max")):
    return " / ".join(str(d[k]) for k in keys) if d else "–"


def markdown(r):
    dev = r.get("device") or {}
    L = [f"# Runtime of the live 3D pipeline: {r['flight']} ({dev.get('gpu', '?')}, {dev.get('machine', '?')})", ""]
    if r["speed"] != 1.0:
        L += [f"**Replayed at {r['speed']:g}x real time** (capture intervals divided by {r['speed']:g}).", ""]
    L += [f"{r['captures']} captures, median interval {r['capture_interval_s']} s (wall). Times in ms unless marked.", "",
          "## Findings", ""] + [f"- {v}" for v in r["verdict"]] + [""]
    k = r.get("keyframes") or {}
    if k:
        fs = k.get("feature_store") or {}
        L += [f"Image scale {k.get('scale')}; CPU worker threads: {'yes' if k.get('cpu_worker') else 'no'}; keyframes "
              f"{k['keyframes']} of {k['captures']} ({k['share']:.0%}); cross-line pairs {k['cross_pairs']} "
              f"({k['cross_pairs_per_keyframe']} per keyframe), consecutive {k['consecutive_pairs']}"
              + (f"; features: peak {fs.get('peak_in_ram')} captures in RAM, {fs.get('on_disk')} keyframes on disk, "
                 f"{fs.get('reloaded')} read back ({fs.get('reload_ms')} ms), spilled in {fs.get('spill_ms')} ms"
                 if fs else ""), ""]
    u = r["utilisation"]
    L += ["## Utilisation (share of the time each process was working)", "",
          f"| Process | Whole flight | On passes | In transitions | Busiest {u['window_s']} s |", "|---|---|---|---|---|"]
    for p, lab in (("frontend", "Front-end main thread (GPU)"), ("prep", "Front-end prep thread (CPU)"),
                   ("post", "Front-end post thread (CPU)"), ("mapper", "Mapper process (CPU)")):
        v = u.get(p)
        if not v:
            continue
        L.append(f"| {lab} | {v['flight']:.0%} | {v['passes']:.0%} | "
                 f"{'–' if v['transitions'] is None else format(v['transitions'], '.0%')} | {v['busiest_window']:.0%} |")
    L += ["", f"Mapper CPU time per wall time while working: {u['mapper']['cpu_per_wall']} (BLAS / OpenCV threads).", ""]
    L += ["## Backlog per pass and per transition", "",
          "Captures waiting / front-end matching queue / mapper queue: at the segment's end (max in it). Latency: "
          "capture released -> its trees in the map, median / max (s).", "",
          "| # | Segment | Lines | Captures | Start s | Length s | Front-end busy | Mapper busy | Captures waiting | "
          "Matching queue | Mapper queue | Latency s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def bl(d):
        return f"{d['at_end']} ({d['max']}; min {d['min']})" if d else "–"
    for k, s in enumerate(r["segments"]):
        L.append(f"| {k} | {s['kind']} | {','.join(map(str, s['lines']))} | {s['captures']} | {s['start_s']} | "
                 f"{s['duration_s']} | {s['frontend_busy']:.0%} | {s['mapper_busy']:.0%} | "
                 f"{bl(s.get('captures_waiting'))} | {bl(s.get('frontend_queue'))} | {bl(s.get('mapper_inbox'))} | "
                 f"{_fmt(s['latency_s'], ('median', 'max'))} |")
    lt = r["latency_ms"]
    L += ["", "## Latency: capture released -> its trees in the map (ms, median / p90 / max)", "",
          f"- all captures: {_fmt(lt['all'])}", f"- on passes: {_fmt(lt['passes'])}",
          f"- in transitions: {_fmt(lt['transitions'])}", ""]
    e = r["end_of_flight"]
    L += ["## End of the flight", "",
          f"- last capture released at {e['last_release_s']} s; {e['frontend_queue_at_last_capture']} pairs still "
          f"queued in the front-end, done {e['frontend_drained_after_s']} s later",
          f"- mapper handled its last message {e['mapper_last_message_after_s']} s after the last release",
          f"- final map (last closures, de-duplication, full adjustment, outputs): {e['final_map_s']} s", ""]
    L += ["## Front-end per capture (median / p90 / max)", "", "| Stage | Passes | Transitions |", "|---|---|---|"]
    for k, v in r["frontend_capture_ms"].items():
        L.append(f"| {k} | {_fmt(v['passes'])} | {_fmt(v['transitions'])} |")
    L += ["", "## Front-end per pair (median / p90 / max; n)", "", "| Step | ms | n |", "|---|---|---|"]
    for k, v in r["frontend_pair_ms"].items():
        L.append(f"| {k} | {_fmt(v)} | {v['n'] if v else '–'} |")
    L += ["", "## Mapper (median / p90 / max; n; total s)", "", "| Step | ms | n | total s |", "|---|---|---|---|"]
    for k, v in r["mapper_ms"].items():
        L.append(f"| {k} | {_fmt(v)} | {v['n'] if v else '–'} | {v['total_s'] if v else '–'} |")
    g = r["growth"]
    L += ["", "## Growth with the flight (what limits a larger field)", "",
          f"- mapper per capture, closures excluded: median {g['mapper_capture_ms_without_closures']['first_third_median']} "
          f"ms in the first third of the flight, {g['mapper_capture_ms_without_closures']['last_third_median']} ms in "
          f"the last; slope {g['mapper_capture_ms_without_closures']['slope_ms_per_100_captures']} ms per 100 captures",
          "- by stage, median in the first / last third (ms): " + ", ".join(
              f"{lab} {g['mapper_stage_ms_first_vs_last_third'][k][0]} / {g['mapper_stage_ms_first_vs_last_third'][k][1]}"
              for k, lab in (("verify_ms", "3D pair checks"), ("solve_ms", "window bundle adjustment"),
                             ("links_ms", "crown links"), ("assoc_ms", "association"))),
          f"- front-end cross-line candidate search: slope {g['candidate_search_ms']['slope_ms_per_100_captures']} ms "
          f"per 100 captures (last capture {g['candidate_search_ms']['last_capture_ms']} ms)"]
    if g.get("closure_check_ms"):
        cc = g["closure_check_ms"]
        L.append(f"- loop-closure checks with a full adjustment: {cc['checks']}; time ~ captures^"
                 f"{cc['power_law_exponent']}; projected " + ", ".join(f"{v:.0f} ms at {k}" for k, v in cc["projected_ms"].items()))
    for k, v in (g.get("memory") or {}).items():
        L.append(f"- {k}: peak {v['peak']:.0f} MB, {v['mb_per_100_captures']} MB per 100 captures")
    if r.get("tegrastats"):
        t = r["tegrastats"]
        L += ["", "## tegrastats", "", "- " + ", ".join(f"{k} {v}" for k, v in t.items())]
    m = r.get("memory") or {}
    if m:
        L += ["", "## Memory (MB)", "", "- " + ", ".join(f"{k} {v}" for k, v in m.items())]
    return "\n".join(L) + "\n"


def plot(path, caps, segs, fe_iv, mp_iv, St, S, closures, T0, win, info, cpu_iv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t_end = segs[-1]["end"]
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=False,
                           gridspec_kw=dict(height_ratios=[1, 1.2, 1, 1], hspace=0.7))
    for a in ax[:3]:
        for s in segs:
            if not s["mapping"]:
                a.axvspan(s["start"], s["end"], color=BAND, lw=0, zorder=0)
        a.set_xlim(0, t_end)
    edges = np.arange(0, t_end + win, win)
    mid = edges[:-1] + win / 2
    fb = [busy(fe_iv, a, a + win) / win * 100 for a in edges[:-1]]
    mb = [busy(mp_iv, a, a + win) / win * 100 for a in edges[:-1]]
    ax[0].plot(mid, fb, color=S1, lw=2, label="Front-end main thread (GPU)")
    ax[0].plot(mid, mb, color=S2, lw=2, label="Mapper (CPU process)")
    if cpu_iv is not None and len(cpu_iv):
        cb = [busy(cpu_iv, a, a + win) / win * 100 for a in edges[:-1]]
        ax[0].plot(mid, cb, color=S3, lw=2, label="Front-end CPU workers (prep + post, % of one core)")
    ax[0].set_ylim(0, 105)
    ax[0].set_ylabel("busy %")
    ax[0].set_title(f"Busy share per {win:g} s (grey: transitions, no detection)", loc="left", fontsize=10, color=INK)
    if len(St):
        for key, col, lab in (("fe_queue", S1, "Pairs waiting for matching (front-end)"),
                              ("mapper_inbox", S2, "Messages waiting for the mapper"),
                              ("in_q", S3, "Captures waiting for the front-end")):
            if key in S:
                ax[1].step(St, S[key], where="post", color=col, lw=2, label=lab)
    ax[1].set_ylabel("items waiting")
    ax[1].set_title("Backlogs", loc="left", fontsize=10, color=INK)
    x = [c["rel"] for c in caps if c["latency_s"] is not None]
    y = [c["latency_s"] for c in caps if c["latency_s"] is not None]
    ax[2].plot(x, y, "o", ms=3.5, color=S1, mec="white", mew=0.6)
    ax[2].set_ylabel("s")
    ax[2].set_title("Latency: capture released -> its trees in the map", loc="left", fontsize=10, color=INK)
    ax[2].set_xlabel("seconds after the first capture (wall clock)", color=INK2)
    cl = [c for c in closures if c["full_ba_runs"]]
    if cl:
        ax[3].plot([c["caps"] for c in cl], [c["ms"] / 1000 for c in cl], "o", ms=5, color=S2, mec="white", mew=0.6)
    ax[3].set_xlabel("captures in the map", color=INK2)
    ax[3].set_ylabel("s")
    ax[3].set_title("Loop-closure checks with a full bundle adjustment: time vs map size", loc="left", fontsize=10, color=INK)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color("#bbbbbb")
        a.tick_params(colors=INK2, labelsize=8)
        a.set_ylim(bottom=0)
    ax[0].set_ylim(0, max(125, ax[0].get_ylim()[1] * 1.2))
    ax[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False, ncol=3)
    ax[0].legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92, edgecolor="none", ncol=3)
    dev = info.get("device") or {}
    sp = info.get("speed", 1.0)
    fig.suptitle(f"Live 3D mapping, {info.get('flight')}: {dev.get('gpu', '')} ({dev.get('machine', '')})"
                 + (f", replayed at {sp:g}x" if sp and sp != 1 else ""), x=0.01, y=0.95, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(cfg):
    """python -m trail runtime: the runtime analysis of the page's run (section `runtime`: run, default the replay's
    output folder)."""
    from .run import SECTION_DEFAULTS, replay_out
    sec = cfg.section("runtime", SECTION_DEFAULTS["runtime"])
    r = cfg.path(sec["run"]) if sec["run"] else replay_out(cfg)
    res = analyse(r)
    print("\n".join(res["verdict"]))
    print(f"-> {Path(r) / 'runtime' / 'runtime.md'}")
