"""Mapping commands: replay, remap, evaluate-map, video (config sections `replay`, `remap`, `mapping`, `video`).

replay: the flight's raw captures are released at their recorded times (or as fast as possible) to the front-end and
a mapper process builds the tree map. Mapping settings = settings.py DEFAULTS < the page's `mapping` section <
`flight_settings[<flight>]`, then scaled to the run's image size (scaled.py).

Processes and threads:
  camera thread    releases each capture's raw TIFFs at its recorded time (replay.Replay)
  front-end        frontend.FrontEnd, in three stages (mapping.cpu_worker: prep and post on worker threads)
    prep thread    (CPU) parse, radiance, downsample (mapping.scale), alignment, composite
    main thread    (GPU) XFeat, gate / lines / keyframes / partners, detection network; queued pair matching whenever
                   no capture is waiting (matches only: the mapper checks the pairs)
    post thread    (CPU) overlap removal, NDVI / PRI, saving the frame and masks
  mapper process   (CPU, mapper_threads BLAS / OpenCV threads) 3D pair checks, feature tracks, window bundle
                   adjustment per capture, loop closures by trial adjustment, trees (mapper.Mapper)
No mosaic is drawn live: the run saves the composites (frames/) and the 6-DoF poses (poses.npz); `trail mosaic`
draws it after the flight, for evaluation.

Timing records in <run>/runtime/: frontend_events.json (every capture and pair matching on the main thread, the prep
and post threads' work, feature store), mapper_events.json (every message: sent / taken / done, queue left behind it;
every loop-closure check), samples.json (every 0.25 s: queue lengths, memory of both processes). runtime.py turns
them into runtime.md (`trail runtime`, also at the end of every replay).

remap: only the mapper, on a run's saved messages (messages.pkl) and matches (matches.pkl), in the order the live
mapper received them: the run's own settings < the page's `mapping` section < flight settings (a remap page lists only
the settings to change). On the machine that made the run the map is the live map exactly; on another machine it is
close, not identical (OpenCV's USAC and BLAS differ, and discrete closure / merge decisions amplify small differences).

replay.tile (TEST ONLY): the flight repeated n times side by side, each copy shifted east and later in time, so the
map grows n-fold over a larger synthetic field (growth of runtime and memory with the number of captures).
"""
import json
import multiprocessing as mp
import os
import pickle
import platform
import queue
import resource
import threading
import time
from datetime import datetime
from pathlib import Path

from ..core.radiometry import WLS
from .settings import DEFAULTS

SECTION_DEFAULTS = dict(
    replay=dict(out=None, mapper_threads=2, evaluate=True, runtime=True,
                save_matches=True,    # every pair's matches -> <run>/matches.pkl (remap, video; not needed live)
                tile=dict(n=1, gap_m=60.0, gap_s=65.0)),  # TEST ONLY: n copies of the flight, gap_m apart, gap_s later
    remap=dict(run=None, out=None),
    video=dict(run=None, out=None, rate=1.0, fps=10, hold=3.0, vmax=12, max_width=2560, ui_scale=1.0, no_pri_key=True,
               ui_title=None, ui_labels=None, ui_bar=None),
    evaluate_map=dict(run=None),
    runtime=dict(run=None),
)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
STAGES = ("read", "parse", "reflectance", "align", "composite", "xfeat", "match", "detect", "candidates", "queue_wait")


# ---- settings ---------------------------------------------------------------------------------------------------------
def mapping_settings(cfg, flight, base=None):
    """Mapping settings for a flight (full-size pixel values): defaults (or a run's own settings) < page `mapping` <
    flight settings."""
    s = dict(DEFAULTS)
    if base:
        s.update({k: v for k, v in base.items() if k in DEFAULTS})
    unknown = set(cfg.get("mapping") or {}) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"unknown mapping settings in {cfg.page}: {sorted(unknown)}")
    s.update(cfg.get("mapping") or {})
    s.update((cfg.get("flight_settings") or {}).get(flight) or {})
    return s


# runs of the research version (mapping_tests/live3d, before the package; backup/2026-11-30): what a run made before
# the scalability switches did, for keys its run_info.json lacks
_LEGACY_SWITCHES = dict(scale=1.0, cpu_worker=False, keyframes=False, closure_region="all", final_adjust="all",
                        grid_search=False, malloc_trim_every=0)
# keys of the old (2D) mapping section that mean something else now
_LEGACY_2D = {"window", "window_iters", "full_iters", "min_inliers", "ransac_px", "huber"}


def run_settings(info, overrides=None):
    """A run's mapping settings at its image size (what its mapper used), with `overrides` (full-size values) on top.
    Also reads runs of the research version (run_info.json with a `live3d` section)."""
    from .scaled import scale_settings
    over = dict(overrides or {})
    if "live3d" not in info:
        full = dict(DEFAULTS)
        full.update({k: v for k, v in info["settings"].items() if k in DEFAULTS})
        full.update(over)
        return scale_settings(full)[0]
    live = dict(_LEGACY_SWITCHES, **info["live3d"])
    old = info["settings"]  # its front-end pixel settings are already at the run's size
    s = dict(DEFAULTS, **{k: v for k, v in old.items() if k in DEFAULTS and k not in _LEGACY_2D})
    s.update({k: live[k] for k in _LEGACY_SWITCHES})
    s.update({k: v for k, v in live.items() if k in ("kf_overlap", "kf_ram_max", "final_batch_lines")})
    s.update({k: v for k, v in live["cfg3"].items() if k in DEFAULTS})
    s.update({k: v for k, v in live["vcfg"].items() if k in DEFAULTS})
    s.update({k: v for k, v in live["bcfg"].items() if k in DEFAULTS})
    s["mount_pitch_deg"], s["mount_roll_deg"] = live["mount_pitch_deg"], live["mount_roll_deg"]
    s.update((live.get("mount_by_flight") or {}).get(info["flight"]) or {})
    s.update(over)
    work = scale_settings(s)[0]
    for k in ("fallback_px", "fallback_step", "min_pri_px"):
        if k not in over:
            work[k] = old[k]
    return work


def run_scale(info):
    if "live3d" in info:
        return float(info["live3d"].get("scale", 1.0) or 1.0)
    return float(info["settings"].get("scale", 1.0) or 1.0)


def run_paths(cfg, run):
    """Folders of a run's flight on this machine, with the calibration the run used (its own size)."""
    from .scaled import run_calib
    info = json.loads((Path(run) / "run_info.json").read_text())
    paths = {k: str(v) for k, v in cfg.flight_paths(info["flight"]).items()}
    paths["calib"] = str(run_calib(run, paths, run_scale(info)))
    return paths


def replay_out(cfg):
    sec = cfg.section("replay", SECTION_DEFAULTS["replay"])
    return cfg.path(sec["out"]) if sec["out"] else cfg.dir("results") / "mapping" / cfg["flight"]


# ---- replay -----------------------------------------------------------------------------------------------------------
def _meminfo():
    m = {}
    with open("/proc/meminfo") as fh:
        for ln in fh:
            k, v = ln.split(":", 1)
            m[k] = int(v.split()[0]) / 1024
    return m


class Sampler(threading.Thread):
    """Every `every` s: queue lengths and memory (system, front-end process, mapper process)."""

    def __init__(self, state, in_q, mq, every=0.25):
        super().__init__(daemon=True)
        self.state, self.in_q, self.mq, self.every = state, in_q, mq, every
        self.mapper_pid = None
        self.rows = []
        self.stop = False

    def run(self):
        from .mapper import rss_mb
        while not self.stop:
            m = _meminfo()
            fe = self.state.get("fe")
            try:
                inbox = self.mq.qsize()
            except NotImplementedError:
                inbox = None
            self.rows.append(dict(
                t=time.time(), in_q=self.in_q.qsize() + self.state.get("prepped_waiting", 0),
                fe_queue=fe.queued() if fe else 0, fe_cons=len(fe.cons_q) if fe else 0,
                fe_cross=len(fe.deferred) if fe else 0, post_q=self.state.get("post_waiting", 0),
                feats_in_ram=len(fe.store.ram) if fe else 0, mapper_inbox=inbox,
                ram_used_mb=round(m["MemTotal"] - m["MemAvailable"]), swap_used_mb=round(m["SwapTotal"] - m["SwapFree"]),
                fe_rss_mb=rss_mb(), mapper_rss_mb=rss_mb(self.mapper_pid) if self.mapper_pid else None))
            time.sleep(self.every)


def _light(msg):
    """The message without its matches (for messages.pkl), and the matches [(a, b, m)]."""
    out, ms = dict(msg), []
    if msg["kind"] == "capture":
        out["pairs"] = []
        for p in msg["pairs"]:
            q = dict(p)
            m = q.pop("m", None)
            if m is not None:
                ms.append((p["a"], p["b"], m))
            out["pairs"].append(q)
    elif msg["kind"] == "pair":
        m = out.pop("m", None)
        if m is not None:
            ms.append((msg["a"], msg["b"], m))
    return out, ms


def tiled(caps, tile, flight):
    """TEST ONLY: the captures repeated tile['n'] times; copy j is shifted east by j x (the flight's east extent +
    gap_m) and later by j x (its duration + gap_s), and named <flight>t<j>_IMG_xxxx. Returns (captures, shifts)."""
    from ..core.geometry import ll_to_utm, utm_zone
    from ..core.tiff import parse_tiff
    n = int(tile.get("n", 1))
    if n <= 1:
        return caps, {}
    E = []
    for _, files, _ in caps:
        _, m = parse_tiff(files[sorted(files)[0]].read_bytes(), image=False)
        E.append(float(ll_to_utm(m.lat, m.lon, utm_zone(m.lon))[0]))
    width = max(E) - min(E) + 40.0 + float(tile["gap_m"])  # + a footprint
    span = caps[-1][2] - caps[0][2] + float(tile["gap_s"])
    out, shifts = list(caps), {}
    for j in range(1, n):
        for name, files, t in caps:
            nj = name.replace(f"{flight}_", f"{flight}t{j}_", 1)
            out.append((nj, files, t + j * span))
            shifts[nj] = (j * width, j * span)
    return out, shifts


def replay(cfg):
    import cv2
    import numpy as np
    import torch
    from ..core.tiff import parse_tiff
    from .frontend import FrontEnd
    from .mapper import malloc_trim, rss_mb, run_mapper
    from .replay import END, Replay, scan, transect_bearing
    from .scaled import frame_size, scale_settings, scaled_calib, scaled_reference
    sec = cfg.section("replay", SECTION_DEFAULTS["replay"])
    paths = cfg.flight_paths()
    flight = paths["flight"]
    s = mapping_settings(cfg, flight)
    out = replay_out(cfg)
    (out / "runtime").mkdir(parents=True, exist_ok=True)
    m0 = _meminfo()
    ram_start = round(m0["MemTotal"] - m0["MemAvailable"])
    print(f"scanning {paths['raw']} ...", flush=True)
    meta = json.loads((paths["calib"] / "meta.json").read_text())
    roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
    caps = scan(paths["raw"], flight, bands={roles.get(wl, wl) for wl in WLS})
    if s["max_captures"]:
        caps = caps[:s["max_captures"]]
    if (s["transect_gate"] or s["line_mode"] == "reversal") and s["transect_yaw"] is None:
        # no mission bearing given: the axial mode of the flight's sunlight-sensor yaws (a look-ahead over the whole
        # flight, standing in for the mission plan)
        s["transect_yaw"], share = transect_bearing(caps)
        print(f"transect bearing {s['transect_yaw']:.1f} / {s['transect_yaw'] + 180:.1f} deg (DLS yaw; "
              f"{share:.0%} of captures within 15 deg)", flush=True)
    caps, shifts = tiled(caps, sec["tile"], flight)
    print(f"{len(caps)} captures over {caps[-1][2] - caps[0][2]:.0f} s"
          + (f" ({sec['tile']['n']} copies of the flight side by side)" if shifts else "") + f"; results -> {out}",
          flush=True)
    mpaths = {k: str(v) for k, v in paths.items()}
    scale = float(s["scale"] or 1.0)
    if scale != 1.0:  # the whole pipeline at the smaller size: scaled calibration and pixel settings
        img, _ = parse_tiff(next(iter(caps[0][1].values())).read_bytes())
        cam2 = scaled_calib(paths["calib"], out / "calib_scaled", scale, (img.shape[1], img.shape[0]))
        mpaths["calib"] = str(out / "calib_scaled")
        print(f"image size {cam2['frame'][0]} x {cam2['frame'][1]} (scale {scale})", flush=True)
    work, scaled = scale_settings(s)
    ctx = mp.get_context("spawn")
    mq = ctx.Queue()
    in_q = queue.Queue()
    state = dict(prepped_waiting=0, post_waiting=0)
    lock = threading.Lock()

    def count(key, d):  # queue counters shared by the threads (metrics only)
        with lock:
            state[key] += d
    sampler = Sampler(state, in_q, mq)
    sampler.start()
    mapper = ctx.Process(target=run_mapper, args=(work, mpaths, str(out), mq, sec["mapper_threads"]), daemon=False)
    saved = {k: os.environ.get(k) for k in _THREAD_VARS}
    os.environ.update({k: str(sec["mapper_threads"]) for k in _THREAD_VARS})  # the mapper's BLAS must not fight the front-end
    mapper.start()
    for k, v in saved.items():
        os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    sampler.mapper_pid = mapper.pid
    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    record = []
    match_fh = open(out / "matches.pkl", "wb") if sec["save_matches"] else None
    rec = dict(ms=0.0, bytes=0)

    def send(msg):  # main thread only
        a = time.perf_counter()
        msg["t_sent"] = time.time()
        mq.put(msg)  # pickled by the queue's feeder thread: msg is not changed after this
        light, ms = _light(msg)
        record.append(light)
        if match_fh is not None:
            for x in ms:
                pickle.dump(x, match_fh, protocol=4)
            rec["bytes"] = match_fh.tell()
        rec["ms"] += (time.perf_counter() - a) * 1000

    fe = FrontEnd(work, mpaths, out, send, device)
    fe.tile = shifts
    state["fe"] = fe
    fe.warm_up(dict(blobs={k: p.read_bytes() for k, p in caps[0][1].items()}))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    worker = bool(s["cpu_worker"])
    trim_every = int(s["malloc_trim_every"] or 0)
    events = queue.Queue()          # to the main thread: ("cap", prepared) / ("posted", ...) / ("end",)
    post_q = queue.Queue(maxsize=3)
    slots = threading.Semaphore(2)  # prepared captures ahead of the main thread (bounds their memory)
    prep_ev, post_ev, ev = [], [], []

    def prep_loop():
        while True:
            item = in_q.get()
            if isinstance(item, str) and item == END:
                events.put(("end",))
                return
            slots.acquire()
            a = time.time()
            p = fe.prepare(item)
            b = time.time()
            p["t_prep_start"] = a
            prep_ev.append(dict(name=item["name"], t0=a, t1=b))
            count("prepped_waiting", 1)
            events.put(("cap", p))

    def post_loop():
        while True:
            job = post_q.get()
            if job is None:
                post_q.task_done()
                return
            a = time.time()
            name, recs, t = fe.post(job)
            b = time.time()
            post_ev.append(dict(name=name, t0=a, t1=b, **{k: round(v, 2) for k, v in t.items()}))
            count("post_waiting", -1)
            events.put(("posted", name, recs, t))
            post_q.task_done()

    def matching():
        r0, a = rec["ms"], time.time()
        r = fe.do_queued()
        b = time.time()
        ev.append(dict(kind=r["kind"], a=r["a"], b=r["b"], t0=a, t1=b, extract_ms=r["extract_ms"],
                       match_ms=r["match_ms"], matches=r["matches"], record_ms=round(rec["ms"] - r0, 2),
                       fe_queue=fe.queued(), in_q=in_q.qsize()))

    def mapper_alive():
        if not mapper.is_alive():
            raise SystemExit(f"the mapper process ended (exit {mapper.exitcode}); see {out / 'mapper.log'}")

    def capture(p):
        mapper_alive()
        backlog = in_q.qsize() + state["prepped_waiting"]
        fe.overlap_ms, fe.overlap_calls, r0 = 0.0, 0, rec["ms"]
        a = time.time()
        t, job = fe.process(p, backlog, a)
        b = time.time()
        name = p["item"]["name"]
        e = dict(kind="capture", name=name, t0=a, t1=b, t_release=p["item"]["t_release"], mapping=job["inst"] is not None,
                 keyframe=name in fe.kf_set, line=fe.line, input_backlog=backlog, candidates_ms=round(fe.overlap_ms, 2),
                 candidate_tests=fe.overlap_calls, record_ms=round(rec["ms"] - r0, 2), fe_queue=fe.queued(),
                 in_q=in_q.qsize(), feats_in_ram=len(fe.store.ram),
                 **{k: round(float(t[k]), 2) for k in STAGES if t.get(k) is not None})
        ev.append(e)
        return job, e

    def posted(evt):
        a = time.time()
        fe.on_posted(*evt[1:])
        ev.append(dict(kind="flush", name=evt[1], t0=a, t1=time.time()))

    def progress(n, e, own):
        print(f"{n:4d}/{len(caps)} {e['name']}: line {e['line']}{' KF' if e['keyframe'] else ''}, "
              f"{'mapped' if e['mapping'] else 'localisation only'}, {own}, captures waiting {e['input_backlog']}, "
              f"matching queue {fe.queued()}, mapper inbox {sampler.rows[-1]['mapper_inbox'] if sampler.rows else '-'}",
              flush=True)

    t0 = time.time()
    rep = Replay(caps, in_q, s["speed"], s["max_backlog"])
    rep.start()
    n = 0
    if worker:
        threads = [threading.Thread(target=prep_loop, daemon=True), threading.Thread(target=post_loop, daemon=True)]
        for th in threads:
            th.start()
        while True:
            try:
                evt = events.get_nowait()
            except queue.Empty:
                if fe.runnable():  # queued matching runs whenever no capture or result is waiting
                    matching()
                    continue
                evt = events.get()
            if evt[0] == "posted":
                posted(evt)
                continue
            if evt[0] == "end":
                break
            p = evt[1]
            slots.release()
            count("prepped_waiting", -1)
            job, e = capture(p)
            count("post_waiting", 1)
            a = time.time()
            post_q.put(job)  # blocks while the post thread is 3 captures behind
            e["post_wait_ms"] = round((time.time() - a) * 1000, 2)
            n += 1
            if trim_every and n % trim_every == 0:
                malloc_trim()
            progress(n, e, f"main thread {(e['t1'] - e['t0']) * 1000:.0f} ms")
    else:
        while True:
            if fe.runnable() and in_q.empty():
                matching()
                continue
            item = in_q.get()
            if isinstance(item, str) and item == END:
                break
            a = time.time()
            p = fe.prepare(item)
            p["t_prep_start"] = a
            prep_ev.append(dict(name=item["name"], t0=a, t1=time.time()))
            job, e = capture(p)
            a = time.time()
            name, recs, t = fe.post(job)
            post_ev.append(dict(name=name, t0=a, t1=time.time(), **{k: round(v, 2) for k, v in t.items()}))
            posted(("posted", name, recs, t))
            n += 1
            if trim_every and n % trim_every == 0:
                malloc_trim()
            progress(n, e, f"own work {(time.time() - e['t0']) * 1000:.0f} ms")
    t_last = time.time()
    left = fe.queued()
    if worker:  # the rest: post jobs, then queued matching (each waiting for its capture's message)
        post_q.join()
        while fe.outbox or fe.queued():
            try:
                evt = events.get_nowait()
            except queue.Empty:
                evt = None
            if evt is not None and evt[0] == "posted":
                posted(evt)
            elif fe.runnable():
                matching()
            elif evt is None:
                mapper_alive()
                time.sleep(0.001)
        post_q.put(None)
    else:
        while fe.queued():
            matching()
    t_end = time.time()
    if fe.outbox:
        raise RuntimeError(f"{len(fe.outbox)} capture messages never sent")
    mq.put("END")
    if s["save_masks"]:
        (out / "masks.json").write_text(json.dumps(fe.masks))
    with open(out / "messages.pkl", "wb") as fh:  # front-end output without the matches (those are in matches.pkl)
        pickle.dump(record, fh)
    if match_fh is not None:
        match_fh.close()
    if (out / "kf_features").is_dir():  # keyframe features spilled to disk: only needed during the flight
        import shutil
        shutil.rmtree(out / "kf_features", ignore_errors=True)
    fe_rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / "runtime" / "frontend_events.json").write_text(json.dumps(dict(
        events=ev, prep_events=prep_ev, post_events=post_ev, cpu_worker=worker, t_start=t0, t_first_release=rep.t0,
        t_last_capture_done=t_last, t_drained=t_end, queue_left_at_last_capture=left,
        record_ms_total=round(rec["ms"], 1), matches_bytes=rec["bytes"], capture_times=[c[2] for c in caps],
        keyframes=len(fe.keyframes), feature_store=fe.store.summary()), default=float))
    info = dict(
        pipeline="TRAIL live 3D mapping", started=datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        flight=flight, flight_dir=mpaths["root"], paths=mpaths, page=str(cfg.page), captures=len(caps), processed=n,
        skipped_off_transect=len(fe.skipped), dropped=rep.dropped, flight_s=round(caps[-1][2] - caps[0][2], 1),
        replay_wall_s=round(t_last - t0, 1), speed=s["speed"],
        deferred_pairs=sum(e["kind"] in ("consecutive", "cross") for e in ev),
        deferred_left_at_end=left, deferred_after_end_s=round(t_end - t_last, 1), keyframes=len(fe.keyframes),
        pixel_settings_scaled=scaled, tile=sec["tile"] if shifts else None, mapper_threads=sec["mapper_threads"],
        device=dict(machine=platform.machine(), node=platform.node(), python=platform.python_version(),
                    torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, opencv=cv2.__version__,
                    gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu", cpus=os.cpu_count()),
        settings=s)
    tegra = Path("/etc/nv_tegra_release")
    if tegra.exists():
        info["device"]["l4t"] = tegra.read_text().split("\n")[0]
    print(f"front-end done ({len(fe.keyframes)} keyframes of {n} captures); waiting for the mapper ...", flush=True)
    mapper.join()
    sampler.stop = True
    sampler.join(timeout=2)
    (out / "runtime" / "samples.json").write_text(json.dumps(sampler.rows))
    info["mapper_finish_s"] = round(time.time() - t_end, 1)
    m = _meminfo()
    info["memory"] = dict(
        torch_allocated_peak_MB=round(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None,
        torch_reserved_peak_MB=round(torch.cuda.max_memory_reserved() / 2 ** 20) if device == "cuda" else None,
        frontend_rss_peak_MB=round(fe_rss_peak), system_ram_total_MB=round(m["MemTotal"]),
        system_ram_used_start_MB=ram_start,
        system_ram_used_peak_MB=max((r["ram_used_mb"] for r in sampler.rows), default=None),
        swap_used_peak_MB=max((r["swap_used_mb"] for r in sampler.rows), default=None),
        mapper_rss_peak_MB=max((r["mapper_rss_mb"] or 0 for r in sampler.rows), default=None),
        frontend_rss_end_MB=round(rss_mb() or 0))
    (out / "run_info.json").write_text(json.dumps(info, indent=1, default=str))
    if mapper.exitcode != 0:
        raise SystemExit(f"mapper failed (exit {mapper.exitcode}); see {out / 'mapper.log'}")
    if sec["evaluate"]:
        from .evaluate import evaluate
        ref = paths["reference"]
        if scale != 1.0 and ref.exists():  # the offline reference crowns at the run's image size
            ref = scaled_reference(ref, out / "reference_scaled", frame_size(*json.loads(
                (paths["calib"] / "camera.json").read_text())["frame"], scale))
        evaluate(out, ref)
    if sec["runtime"]:
        from .runtime import analyse
        analyse(out)
    print(f"done: {out}", flush=True)
    return out


# ---- remap, video, evaluate-map --------------------------------------------------------------------------------------
def read_matches(path):
    M = {}
    if not Path(path).exists():
        return M
    with open(path, "rb") as fh:
        while True:
            try:
                a, b, m = pickle.load(fh)
            except EOFError:
                return M
            M[(a, b)] = m


def remap_run(src, out, s, paths):
    """The mapper alone on run src's saved messages and matches (in the order the live mapper got them) -> out.
    s: mapping settings at the run's image size. Returns the finished mapper."""
    import cv2
    from .mapper import Mapper
    cv2.setNumThreads(2)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(src) / "messages.pkl", "rb") as fh:
        msgs = pickle.load(fh)
    M = read_matches(Path(src) / "matches.pkl")
    if not M:
        raise SystemExit(f"{src} has no matches.pkl (replay.save_matches): the mapper needs each pair's matches")
    m = Mapper(s, paths, out)
    t0 = time.time()
    for msg in msgs:
        if msg["kind"] == "capture":
            msg = dict(msg, pairs=[dict(p, m=M.get((p["a"], p["b"]))) for p in msg["pairs"]])
        elif msg["kind"] == "pair":
            msg = dict(msg, m=M.get((msg["a"], msg["b"])))
        m.handle(msg)
    m.finish()
    print(f"mapper on {len(msgs)} messages: {time.time() - t0:.1f} s", flush=True)
    return m


def _reference(run, paths, scale):
    """The flight's reference crowns at the run's image size (for the evaluation's crown agreement)."""
    from .scaled import frame_size, scaled_reference
    ref = Path(paths["reference"])
    if scale == 1.0 or not ref.exists():
        return ref
    out = Path(run) / "reference_scaled"
    if (out / "crowns.json").exists():
        return out
    W, H = json.loads((Path(paths["calib"]) / "camera.json").read_text())["scale"]["frame_full"]
    return scaled_reference(ref, out, frame_size(W, H, scale))


def remap(cfg):
    """The mapper alone on a run's saved messages and matches, with the page's mapping settings on top of the run's."""
    from .evaluate import evaluate
    sec = cfg.section("remap", SECTION_DEFAULTS["remap"])
    src = cfg.path(sec["run"]) if sec["run"] else replay_out(cfg)
    out = cfg.path(sec["out"]) if sec["out"] else src.parent / f"{src.name}_remap"
    info = json.loads((src / "run_info.json").read_text())
    flight = info["flight"]
    over = dict(cfg.get("mapping") or {})
    over.update((cfg.get("flight_settings") or {}).get(flight) or {})
    s = run_settings(info, over)
    paths = run_paths(cfg, src)
    remap_run(src, out, s, paths)
    for f in ("run_info.json", "masks.json", "messages.pkl"):
        if (src / f).exists():
            (out / f).write_bytes((src / f).read_bytes())
    if (src / "frames").is_dir() and not (out / "frames").exists():  # for `video` and `mosaic`
        os.symlink((src / "frames").resolve(), out / "frames")
    if over:
        print(f"settings changed from the run's: {over}", flush=True)
    evaluate(out, _reference(out, paths, run_scale(info)))
    a_, b_ = (json.loads((d / "calibration.json").read_text()) for d in (src, out))
    print(f"run: {a_['ids']} trees, {len(a_['loop_closures'])} closures; remap: {b_['ids']} trees, "
          f"{len(b_['loop_closures'])} closures -> {out}", flush=True)


def evaluate_map(cfg):
    from .evaluate import evaluate
    run = cfg.path(cfg.section("evaluate_map", SECTION_DEFAULTS["evaluate_map"])["run"]) or replay_out(cfg)
    info = json.loads((run / "run_info.json").read_text())
    evaluate(run, _reference(run, run_paths(cfg, run), run_scale(info)))
    print(f"wrote {run / 'evaluation.md'}")


def video(cfg):
    """Live-mapping video of a run. A replay does not record the map after every capture (mapping.history: its cost
    grows with the map), so the run's messages and matches go through the mapper again with the record on, into
    <video>/mapper_record/ (on the machine that made the run, the live map exactly: checked and reported). Then
    video.py draws it: the capture panel, the map at that moment, the health maps; captures of a run at a smaller size
    shown at the full-size panel."""
    import csv
    import numpy as np
    from .video import make_video
    sec = cfg.section("video", SECTION_DEFAULTS["video"])
    src = cfg.path(sec["run"]) if sec["run"] else replay_out(cfg)
    out = cfg.path(sec["out"]) if sec["out"] else src / "video"
    work = out / "mapper_record"
    info = json.loads((src / "run_info.json").read_text())
    s = dict(run_settings(info), history=True)
    paths = run_paths(cfg, src)
    remap_run(src, work, s, paths)
    rows = lambda p: {r["crown_id"]: (float(r["east_utm17n"]), float(r["north_utm17n"]))  # noqa: E731
                      for r in csv.DictReader(open(p / "trees.csv"))}
    ra, rb = rows(src), rows(work)
    same = set(ra) == set(rb) and max((np.hypot(ra[k][0] - rb[k][0], ra[k][1] - rb[k][1]) for k in ra), default=0) < 1e-6
    print(f"live map reproduced: {same} ({len(ra)} / {len(rb)} trees)", flush=True)
    fr = work / "frames"
    if not fr.exists():
        os.symlink((src / "frames").resolve(), fr)
    make_video(work, sec["rate"], sec["fps"], sec["hold"], sec["vmax"], out, max_width=sec["max_width"],
               ui=sec["ui_scale"], no_pri_key=sec["no_pri_key"], ui_title=sec["ui_title"],
               ui_labels=sec["ui_labels"], ui_bar=sec["ui_bar"])
    (Path(out) / "made_by.txt").write_text(
        f"trail video: the run's messages and matches through the mapper with the per-capture record "
        f"(map reproduced: {same}); video settings {dict(sec)}\n")
