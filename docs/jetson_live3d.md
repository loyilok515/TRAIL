# Live 3D mapping on the Jetson Orin (2026-11-30)

**Since 2026-11-30 this pipeline is TRAIL's** (`trail/mapping`; Jetson test: `scripts/JETSON_TEST.md`). The research code
and the runs below are in `backup/2026-11-30/mapping_tests/`.

The 3D mapper (`backup/2026-11-30/mapping_tests/mapper3d`, the final variant `v3u_fix`) was run live, inside TRAIL's real-time replay, on
the Jetson.
- **The package:** `backup/2026-11-30/mapping_tests/live3d/`. The front-end only matches pairs, and the mapper checks them in 3D.
- **The tarball:** `trail_live3d_0011SET_0010SET.tar.gz` (built 2026-11-25), run by `run_jetson3d.sh`.
- **The board:** 15 W, L4T R36.4.4, torch 2.8, OpenCV 4.11, the same as TRAIL's earlier Orin runs.
- **Data:** `backup/2026-11-30/mapping_tests/out_jetson/`. The Jetson-side summary (`jetson_20261130_1440_summary.zip`) adds a per-stage
  breakdown, hardware use and an image-resolution study.

**Re-run with the scalable version (2026-11-30, 20:20): see the last section.** It answers the limits below on the
Orin: front-end and mapper loads down, every queue emptied in every transition, latency max 12.0 -> 2.0 s, memory
down. The sections in between describe the first version.

## Verdict (first version)

- **Real time on 0011, with the same map as on the desktop.**
- **No backlog builds up while the drone flies below ~5.5 m/s** (at 0011's ~7 m capture spacing).
- **Faster flight overloads the front-end.** The bottleneck is the GPU thread, not the 3D mapper. TRAIL's 2D front-end
  has the same limit and is slower.
- **Not yet scalable to large fields:**
  - front-end memory runs out around 750-800 captures;
  - every loop-closure check adjusts all captures at once (a dense solve).
  - Both need changes before TRAIL can claim large fields (last section).

## Runtime on flight 0011 (242 captures, 435 s, 12 passes)

| | Orin | Desktop (RTX 4070) |
|---|---|---|
| Busy share, front-end: flight / passes / busiest 10 s | 65% / 71% / 100% | 10% / 12% / 25% |
| Busy share, mapper: flight / passes / busiest 10 s | 33% / 32% / 71% | 11% / 12% / 23% |
| Transitions where the matching / mapper queue emptied | 11 / 12 of 12 | 12 / 12 of 12 |
| Latency, capture -> its trees in the map: median / p90 / max | 1.39 / 7.25 / 12.0 s | 0.23 / 0.73 / 1.37 s |
| Loop-closure check: median / max | 1.76 / 3.46 s | 0.58 / 1.16 s |
| After the last capture: mapper caught up / final map | 3.8 s / 22.3 s | 1.2 s / 7.5 s |
| Peak memory: front-end / mapper / system (of 7.6 GB) | 2.2 / 0.28 / 5.5 GB (swap 0.9 GB) | 2.8 / 0.31 GB / – |

No capture was dropped (242 of 242 processed).

![Busy share, backlogs, latency and loop-closure time on the Orin](figures/live3d_runtime_0011SET_orin.png)

The five backlog peaks (second panel) are lines 1-5. From line 6 on, the queues stay below 10 items.

## The front-end limit is ground speed

The camera triggers by distance: one capture every ~7 m on every pass of 0011. So the capture rate follows the flight
speed, and 0011 was flown at two speeds.

| 0011 passes | Ground speed | Capture interval | Front-end work needed / time available | Matching queue, max | Latency, max |
|---|---|---|---|---|---|
| Lines 1-5 | 8.7-11.5 m/s | 0.63-0.84 s | 144-179% | 101 pairs | 12 s |
| Lines 6-11 | 3.5 m/s | 2.0 s | 66-69% | 10 pairs | 4.7 s |

A mapped capture costs the front-end ~1.27 s on the Orin (means over 0011's transect captures):

| Stage | ms |
|---|---|
| Preprocessing (parse, reflectance, alignment, composite) | 86 |
| XFeat features | 140 |
| Crowns: detection 394, overlap removal 23, NDVI / PRI 94 | 511 |
| Candidate search, saving frame / masks, bookkeeping | 40 |
| Matching, consecutive pairs (1.96 x 92) | 180 |
| Matching, cross-line pairs (3.6 x 86) | 311 |
| **Total** | **1266** |

- **The sustainable ground speed is ~5.5 m/s** (7 m per ~1.27 s).
- **Above that, the backlog grows through each pass,** and the 2-6 s turns between passes cannot clear it.
- **Flight 0010 (~10 m/s, a capture every 0.9 s) shows the same limit.** The matching queue reached 56 pairs, latency
  10.9 s; 51 pairs were left at the last capture, cleared 7.6 s later.
- **TRAIL's 2D front-end costs more:** ~1.47 s per mapped capture on the Orin, with its 2D RANSAC on every pair. The
  3D front-end drops that RANSAC.

![Front-end and mapper work per capture, and the line-end loop-closure checks (Jetson-side summary)](figures/live3d_decomposition_0011SET_orin.png)

The dashed line in the top two panels is the flight's median capture interval (1.88 s). Lines 1-5 were flown at
0.63-0.84 s.

## The mapper keeps up

- **Light load:** 277 ms per transect capture (15% of a 1.88 s interval), plus the loop-closure checks.
- **Its queue emptied in every transition,** and pass-end backlogs did not grow from pass to pass.
- **The spikes are the loop-closure checks:** 48 in flight, 83 s in total.
  - Each accepted closure runs two adjustments over all captures: the trial (undone in 44 of 45 checks), then the
    re-solve.
  - 38 of the 48 checks are the periodic ones (every 10 s of capture time), and 28 of those ran during passes.

## Map quality: the Orin's map equals the desktop's

Scored against the Pix4D mosaic (`backup/2026-11-30/mapping_tests/out/groundtruth/`):

| 0011 | 2D (TRAIL now) | 3D offline (v3u_fix) | 3D live, desktop | 3D live, Orin |
|---|---|---|---|---|
| Tree IDs | 281 | 251 | 256 | 255 |
| Capture positions, median / p90 (m) | 2.78 / 9.02 | 1.54 / 6.80 | 1.52 / 6.77 | 1.72 / 6.35 |
| Pass offset (m) | 1.92 | 0.79 | 0.87 | 1.05 |
| IDs per mosaic crown, all / near nadir | 2.19 / 1.69 | 1.68 / 1.36 | 1.69 / 1.30 | 1.73 / 1.35 |
| Cross-pass pairs on different crowns, all / near nadir | 32.4 / 20.9% | 23.9 / 11.8% | 24.7 / 13.4% | 24.4 / 12.9% |
| Confident trees matched one-to-one | 42.6% | 54.5% | 52.8% | 49.2% |

The differences between the three 3D maps are within the 2-5 point run-to-run noise of these metrics.

## Loop closures at line ends only

Test: the mapper replayed on the desktop on the Orin's own messages and matches, as recorded and with the periodic
checks off (`cross_every_s: 0`). Both runs are on the desktop, so they compare like with like (see Caveats).

| | As recorded | Periodic checks off |
|---|---|---|
| Tree IDs | 264 | 272 |
| IDs per mosaic crown | 1.78 | 1.76 |
| Cross-pass pairs on different crowns | 26.0% | 23.7% |
| Capture positions, median / p90 (m) | 1.79 / 6.36 | 1.54 / 6.27 |
| Loop-closure checks in flight (desktop time) | 48 (26.3 s) | 10 (7.7 s) |
| Mapper's in-flight work (desktop time) | 48.2 s | 27.7 s |

- **The map is the same within noise.**
- **71% less loop-closure time and 43% less mapper work in flight.**
- **Every remaining check falls at a line end,** in the transition between passes: the heavy work happens where no
  detection runs.

## Limits for large fields (measured on the Orin)

| Limit | On 0011 (242 captures) | Projection |
|---|---|---|
| Front-end memory: every capture's XFeat features are kept for later pairs (+338 MB per 100 captures; mapper +49) | 5.5 of 7.6 GB, 0.9 GB swap | ~750-800 captures as the board was set up (~1.7 GB was the development session); more on a headless board |
| Loop-closure check: two dense adjustments over all captures | 1.8 s median, 3.5 s max | grows as ~captures^0.87: 5.7 s at 500, 10.4 s at 1000 |
| One full adjustment (bench, synthetic flight with 0011's geometry) | – | 6.5 s at 500, 35 s / 1.85 GB at 1000, 62 s / 2.4 GB at 1250 |
| Window adjustment per capture: its bookkeeping scans the whole map | 86 -> 137 ms, first / last third of the flight | +42 ms per 100 captures |

## Before TRAIL switches to the 3D mapper

**Ready now:**
- **The map is better than the 2D map's on every measure above.**
- **The front-end is cheaper than TRAIL's 2D front-end.**
- **The mapper keeps up on 0011.**
- **Switch with loop closures at line ends only,** and state the speed limit: ~5.5 m/s at 7 m capture spacing on the
  Orin at 15 W.

**Needed for large fields** (then re-test on the Jetson):
1. **Front-end memory:** drop the features of captures that can no longer be a partner (passes well behind the drone).
2. **Bounded loop closures:**
   - adjust only the passes being closed, the rest held fixed;
   - keep the trial adjustment's result instead of undoing it and solving again.
3. **Window adjustment:** bookkeeping indexed by capture, so its cost does not grow with the map.

**For faster flight** (front-end; from the Jetson-side summary):
- **Run the whole pipeline at the detector's working size, 871 x 640.** Measured ~0.1 s per capture saved (~0.2 s
  estimated), same crowns, more inliers.
- **Move the CPU stages to a worker thread,** so the GPU thread only runs detection, XFeat and matching (estimate:
  ~1.27 -> ~1.02 s per capture).
- **Halve the cross-line partners per capture (4 -> 2):** ~0.16 s less matching per capture. Its effect on the map is
  not tested here.

## Caveats

- **One flight, one run each.** The map metrics move by a few points between near-identical runs.
- **Remapping a Jetson run on the desktop gives a close map, not the same map.** The Orin's 0011: 255 trees live, 264
  remapped. OpenCV (4.11 vs 5.0) and BLAS differ, and the discrete loop-closure and merge decisions amplify small
  differences. So settings are compared on one machine.
- **The memory projection includes ~1.7 GB used by the development session** (VS Code server, Claude Code, desktop)
  that a flight computer would not run.
- **The board:** the Jetson-side summary calls it an Orin NX 8 GB, TRAIL's documents an Orin Nano. Its limits at 15 W
  (CPU 1.51 GHz, GPU 625 MHz) match the Orin Nano 8 GB. Worth confirming, since every runtime here scales with it.

## Files

| What | Where |
|---|---|
| The Jetson runs (outputs, timing events, tegrastats, matches) | `backup/2026-11-30/mapping_tests/out_jetson/live3d_0011SET`, `live3d_0010SET` |
| Runtime summaries per run | `backup/2026-11-30/mapping_tests/out_jetson/live3d_*/runtime/runtime.md` |
| Full-adjustment bench | `backup/2026-11-30/mapping_tests/out_jetson/jetson_20261130_1440/ba_scaling.json` |
| Jetson-side summary (breakdown, hardware use, image resolution, scripts) | `backup/2026-11-30/mapping_tests/out_jetson/jetson_20261130_1440_summary.zip` |
| Scores against Pix4D | `backup/2026-11-30/mapping_tests/out/groundtruth/jetson_live3d_0011SET`, `orin0011_exact`, `orin0011_no_periodic` |
| The pipeline, its desktop results and how to run it | `backup/2026-11-30/mapping_tests/live3d/README.md` |

## Re-run with the scalable version (2026-11-30, 20:20, 15 W)

- **What ran:** `trail_live3d_v2_code.tar.gz`, flight 0011SET in real time (`backup/2026-11-30/mapping_tests/live3d/JETSON_TEST.md`).
  The same board, venv and data as the first run.
- **The scalable version** (`docs/live3d_changes.md`):
  - keyframes;
  - CPU stages on two worker threads;
  - the whole pipeline at 871 x 640;
  - loop closures at line ends only, over the lines being closed;
  - `malloc_trim`.
- **Results:** `backup/2026-11-30/mapping_tests/out_jetson_v2/` (from `results_jetson_20261130_2020.zip`).

| 0011SET on the Orin | First version | Scalable version |
|---|---|---|
| Front-end busy: flight / passes / busiest 10 s | 65% / 71% / 100% (one thread) | **41% / 47% / 93%** (main GPU thread); prep 4%, post 8% |
| Mapper busy: flight / busiest 10 s | 33% / 71% | **14% / 29%** |
| Transitions where every queue emptied | 11 of 12 | **12 of 12** |
| Latency, capture -> its trees in the map: median / p90 / max | 1.39 / 7.25 / 12.0 s | **0.96 / 1.25 / 2.04 s** |
| After the last capture: queues empty / mapper caught up | 0.91 / 3.8 s | 0.43 / 0.57 s |
| Loop-closure checks with an adjustment; time at the end of the flight | 40; 3.0-3.5 s | **11; 1.5-1.65 s, level from capture 141 on** |
| Mapper per capture message: median / max | 198 / 3666 ms | 180 / 313 ms |
| Peak memory: front-end / mapper in flight / swap | 2.21 / 0.29 / 0.93 GB | **1.75 / 0.13 / 0.55 GB** |
| GPU busy share; board power while busy | 38%; 9.7 W | 30%; 9.3 W |
| Final map after the flight | 22 s | 42 s |

![Busy share, backlogs, latency and loop-closure time on the Orin, scalable version](figures/live3d_runtime_0011SET_orin_scalable.png)

**The front-end, per mapped capture (rebuilt per pass from the run's messages):**

| 0011 passes | Capture interval | First version: one thread, all stages | Scalable: main thread (XFeat, detection, matching) |
|---|---|---|---|
| Fast, lines 1-5 | 0.71-0.86 s | 1.19-1.27 s: **132-171% load**; matching queue up to 102 pairs, latency up to 12 s | 0.70-0.76 s: **81-107% load**; queue at most 23 pairs, cleared in the next turn; latency at most 2.0 s |
| Slow, lines 6-11 | 2.0 s | ~1.30 s: 65% | ~0.86 s: 43% |

- **Cheaper at 871 x 640:** XFeat 140 -> 93 ms, alignment 19 -> 11 ms, composite 35 -> 16 ms, overlap removal
  25 -> 14 ms.
- **Not cheaper, as expected:** detection 394 -> 383 ms (the network already ran at that size), and matching per pair
  (84-102 ms, set by the 8000 keypoints per channel).
- **Keyframes halved cross-line matching** per capture (~345 -> ~165 ms). Prep (~65 ms) and post (~135 ms) left the
  main thread.
- **Sustainable speed: about 8 m/s** at 0011's 7 m capture spacing (0.86 s of main-thread work per mapped capture,
  steady state), against ~5.5 m/s before. At 0011's fastest passes (~10 m/s) the main thread ran at 102-107%, and
  the short queue cleared in the turns.
- **The main thread is now detection (~45%) and matching (~43%).** The next levers:
  - a faster detector (TensorRT / FP16);
  - matching on one channel (offline: matching -65%, but 40-50% fewer cross-line inliers).

**The map (against Pix4D):**

| 0011SET, scalable version | Orin live | Orin's messages remapped on the desktop | Desktop live |
|---|---|---|---|
| Tree IDs | 252 | 257 | 247 |
| Capture positions, median / p90 (m) | 2.07 / 6.08 | 1.60 / 6.11 | 1.53 / 5.56 |
| Pass offset (m) | 1.60 | 0.89 | 0.85 |
| IDs per mosaic crown, all / near nadir | 1.70 / 1.35 | 1.76 / – | 1.76 / 1.40 |
| Cross-pass pairs on different crowns, all / near nadir | 26.1 / 11.9% | 25.8 / 12.0% | 24.4 / 12.0% |
| Confident trees matched one-to-one | 45.2% | 50.0% | 54.0% |

- **Tree IDs are as good as every 3D run so far:** 1.70 IDs per crown, 11.9% cross-pass merges near nadir. The 2D map
  had 2.19 and 20.9%.
- **The Orin places the passes worse than the desktop**: pass offset 1.60 m vs 0.85 m.
  - **The cause is the mapper's arithmetic on the Orin, not its input.** The Orin's own messages and matches, remapped
    on the desktop, give the desktop's placement (0.89 m).
  - **What differs:** OpenCV 4.11 vs 5.0 in the essential-matrix checks, and numpy / BLAS. Small differences flip a
    few loop-closure decisions: the Orin closed line pairs (2, 6), (4, 9), (4, 10) and not (1, 5), (2, 4).
  - **Not new:** the first version showed the same on Nov 30 (1.05 m on the Orin vs 0.84 m remapped).
  - **To pin it down:** remap on the desktop with OpenCV 4.11, or make the loop-closure acceptance less sensitive.

**Still open:**
- **The final map after the flight takes 42 s on the Orin** (22 s before). At 0011's size the line-block sweep and the
  batched final checks cost more than one adjustment over every capture. They stay bounded on larger fields.
- **The 968-capture field was not run on the Orin** (not part of this test). It ran on the desktop at 4x real time
  (`backup/2026-11-30/mapping_tests/live3d/README.md`).
