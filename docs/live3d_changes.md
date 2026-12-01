# From TRAIL's 2D mapper to the live 3D pipeline: what changed and why

**Applied on 2026-11-30:** TRAIL now runs this pipeline (`trail/mapping`; the settings below are the `mapping` section of
`config.yaml`, e.g. `live3d.keyframes` is now `mapping.keyframes`). The 2D mapper, the research code and its outputs
are in `backup/2026-11-30/`. The text below describes the change as it was proposed.

TRAIL today maps trees with a 2D landmark SLAM (`trail/mapping`). The live 3D pipeline (`backup/2026-11-30/mapping_tests/mapper3d` +
`backup/2026-11-30/mapping_tests/live3d`) replaces its mapper and reorganises its front-end. This page lists every change, what it is
for, and the measurement that justifies it. Numbers are from flight 0011 (242 captures, Pix4D mosaic as ground truth)
unless marked. Sources:
- `backup/2026-11-30/mapping_tests/README.md`: the tests t0-t11;
- `docs/jetson_live3d.md`: the Jetson run of 2026-11-30;
- `backup/2026-11-30/mapping_tests/live3d/README.md`: the scalable version and the large-field test.

## Replay and remap

**Replay** (`python -m trail replay`; live 3D: `run_live3d.py`) runs the whole onboard pipeline on a recorded flight as
if it were flying.
- **Camera thread:** releases each capture's raw TIFFs at the time it was taken (speed 1 = real time).
- **Front-end:** processes each capture as it arrives: composite, detection, features, matching.
- **Mapper process:** builds the tree map from the front-end's messages.
- **What it gives:** the map, the outputs and the timings a flight would give, without flying. It is the test of the
  onboard system, on the desktop or the Jetson.

**Remap** (`python -m trail remap`; live 3D: `remap3d.py`) runs only the mapper, on a replay's saved front-end
messages (`messages.pkl`; the live 3D pipeline also saves every pair's matches, `matches.pkl`).
- **What it skips:** images, detection, the GPU and waiting for capture times. A flight's map is redone in about a
  minute.
- **What it is for:** trying mapper settings on exactly the same input, and inspecting a Jetson run on the desktop.
- **Exactness:** the live 3D map is reproduced exactly on the machine that made the run. On another machine it is
  close but not identical, because OpenCV and BLAS differ (the Orin's 0011: 255 trees live, 264 remapped on the
  desktop).

## Changes to the mapper (the 3D mapper, t3-t8)

| # | Change | What it is for | Why it is needed (measured) |
|---|---|---|---|
| 1 | **6-DoF pose per capture** (camera centre + rotation) instead of the 2D pose (east, north, heading, scale) of a nadir camera | Places each image as the camera actually saw it | The camera is hard-mounted with a ~10 deg pitch offset and tilts with the drone. A nadir model misplaces image centres by metres, in opposite directions on forward and backward passes (t3). |
| 2 | **Pose prior = GPS tag + drone attitude (sunlight-sensor yaw / pitch / roll) x a fixed camera mount** (pitch +10.15, roll -2.09 deg, fitted on the other flight); no GPS lag | A good starting pose before any image is matched | Image centres vs Pix4D: 4.63 / 10.95 m (nadir) -> 1.69 / 6.02 m. The 2D mapper's "GPS lag" was compensating for this tilt: modelled, it goes to ~0 s (t3). |
| 3 | **Pair check in the mapper: essential matrix (USAC) gated by the current 3D poses and canopy surface**, replacing the front-end's 2D similarity RANSAC and its GPS-shift check | Accepts or rejects each matched pair, with parallax modelled | The 2D shift check compared registrations with a nadir GPS prediction and rejected 222 valid ones on 0011 (about 1 pair in 10), leaving 10-17 m seams (openrealm study). USAC: 4.5 ms per pair vs 19.6 ms for the 2D registration (desktop); on the Orin the 2D RANSAC was 82 ms per pair, the front-end's bottleneck. |
| 4 | **Feature tracks + bundle adjustment**: a sliding window of 12 captures after every capture, all captures at a loop closure; numpy only (Schur complement) | Poses from many matches over many captures, not 4 tie points per pair | IDs per mosaic crown 2.19 -> 1.68, confident trees matched one-to-one 42.6% -> 54.5% (t6, t8). |
| 5 | **Canopy surface** (height field from the triangulated points) and **trees as 3D points** (crowns projected at their tree's height) | Relief-corrected positions: tall crowns seen from two passes land in the same place | Pass offset 1.92 -> 0.6-0.8 m (t6). The mosaic on this surface almost closes its seams (openrealm study). |
| 6 | **Crowns left out of the pose solve** (the 2D mapper's crown factors) | Poses from image features only | Removing the crown factors changed nothing in the 2D mapper (t2). |
| 7 | **Three fixes (t8, `fixes.py`)**: loop closures accepted by a trial adjustment; failed pair checks retried around a 2D similarity; crown links shifted by the pair's matches | Fewer split trees on fast, sparse flights | 0010: tree IDs 123 -> 106 (2D: 89), consecutive links back to the 2D level (284 -> 309). |
| 8 | **Unchanged:** association, loop-closure merging, de-duplication, confidence, health (NDVI / PRI), outputs | – | The 3D mapper subclasses TRAIL's `Mapper`. |

**Result, 0011 against Pix4D:**

| | 2D | 3D (scalable, live) |
|---|---|---|
| Capture positions, median / p90 | 2.78 / 9.02 m | 1.53 / 5.56 m |
| IDs per mosaic crown | 2.19 | 1.76 |
| Cross-pass pairs on different crowns | 32.4% | 24.4% |
| Confident trees matched one-to-one | 42.6% | 54.0% |

## Changes to the front-end (live 3D, 2026-11-25 and 2026-11-30)

| # | Change | What it is for | Why it is needed (measured) |
|---|---|---|---|
| 9 | **Matching only**: each pair's XFeat matches go to the mapper with their keypoint identities | The mapper checks pairs in 3D and turns their inliers into tracks (3, 4) | Removes the 2D RANSAC (82 ms per pair on the Orin). Matching stays on the GPU. |
| 10 | **Keyframes** (`keyframes`, `kf_overlap: 0.6`): a capture is a keyframe when it overlaps the last keyframe by less than 60% or starts a line (0011: every 2nd capture). Other captures drop their features once matched to their 1-2 neighbours. Cross-line pairs only between keyframes | Memory and loop-closure matching grow with the keyframes, not with every capture | Front-end memory grew 338 MB per 100 captures on the Orin (RAM full at ~750-800 captures). Cross-line matching was 0.31 s per capture there. On 0011: cross-line pairs 849 -> 374, map unchanged within noise. |
| 11 | **Feature store with a RAM cap** (`kf_ram_max: 100`): older keyframes' features go to disk and are read back if a later pass overlaps them | Bounded front-end memory on any field size | 968 captures: front-end level at ~2.4 GB from capture 200 on; 381 keyframes on disk, 17 read back. |
| 12 | **CPU stages on two worker threads** (`cpu_worker`): prep (radiance, alignment, composite) and post (overlap removal, NDVI / PRI, saving) | The GPU thread runs only detection, XFeat and matching | On the Orin ~240 ms per capture of CPU work ran on the GPU thread, and the GPU was idle (<= 5% load) in 49% of samples (Jetson summary). |
| 13 | **Whole pipeline at 871 x 640** (`scale: 0.6941`), the detector's own working size: radiance at full size, then one area downsample; alignment tables, camera and pixel settings scaled | Less work in every stage after radiance | The detector already resized to 640 internally. On the Orin: XFeat 134 -> 72 ms, overlap removal 25 -> 14 ms. Same crowns (hand-label F1 0.798 -> 0.803), 16-28% more geometric inliers (Jetson summary). Desktop own work per mapped capture 126 -> 105 ms. |
| 14 | **Grid of keyframe footprints for cross-line candidates** (and a bounding-circle test before each footprint overlap) | Candidate search that does not scan every earlier capture | Same candidates; cost flat (0.2 ms) instead of growing with the flight. |
| 15 | **Message order kept with the worker threads**: a capture's message goes when its consecutive pairs are matched and its crowns are done; a cross-line pair only after its newer capture's message; `line_done` after all of the line's messages | The mapper always knows the captures a message names | With the post thread, a pair could otherwise reach the mapper before its capture, and the mapper would drop it. |
| 16 | **Matches saved to `matches.pkl`** (messages without them in `messages.pkl`) | Remap of the 3D mapper (it needs the matches, not just 4 tie points) | ~0.2 ms per pair to write. |

## Changes for scalability in the mapper (2026-11-30)

| # | Change | What it is for | Why it is needed (measured) |
|---|---|---|---|
| 17 | **Loop closures at line ends only** (TRAIL `mapping.cross_every_s: 0`) | Heavy loop-closure work in the transitions between passes, where no detection runs | On the Orin, the 10 s periodic checks were 84% of loop-closure time and 28 of 38 ran during passes. Without them: the same map within noise, 71% less loop-closure time, 43% less mapper work (remap of the Orin's run). |
| 18 | **Regional loop-closure adjustment** (`closure_region: lines`): only the captures of the lines being closed and the current window | Cost bounded by the pass length, not the flight | The adjustment over every capture is a dense 6A x 6A system: on the Orin 35 s and 1.85 GB at 1000 captures (bench). 968 captures at 4x: check 17-19 s -> 0.5-0.7 s, and the mapper queue empties in 48 of 48 transitions instead of 14. |
| 19 | **Final check in batches of at most 6 lines** (`final_batch_lines`) | The pairs still pending at the end stay regional | Decided at once, they spanned the whole 968-capture flight: 14 s and a 1.15 GB spike -> mapper peak 0.35 GB. |
| 20 | **Final adjustment swept over blocks of 3 lines** (`final_adjust: sweep`) | Bounded memory after landing | One adjustment over every capture: 52 s and 4.8 GB at 2000 captures on the desktop (bench). |
| 21 | **Grid search for duplicate trees; overlap removal only around the closed region** (`grid_search`) | Tree clean-up that does not compare all pairs of trees | Same pairs as the n x n search. |
| 22 | **Bundle-adjustment steps copy only the adjusted cameras and points** | Window adjustment that does not grow with the flight | Bit-identical results (checked by remap). |
| 23 | **`malloc_trim` every 10 captures** in both processes (`malloc_trim_every`) | Freed memory returned to the OS | RSS grew 73-75 MB per 100 captures while Python / numpy memory stayed flat: heap fragmentation, not a leak (`LIVE3D_MEMDIAG`). glibc's fixed mmap threshold also fixes it but costs +37% front-end CPU. |
| 24 | **No per-capture map record live** (`history: false`); the final record is written after the flight, and `video3d.py` rebuilds the video afterwards | Live cost that does not grow with the map | The record re-describes the whole map after every capture. |
| 25 | **The front-end stops if the mapper process dies**, and start-up errors go to `mapper.log` | No silent hang | A mapper crash left the front-end blocked on a full queue (TRAIL's replay has the same weakness). |

**Result, 968 captures (0011 four times over) at 4x real time, about the Orin's load on the mapper:**

| | 3D, first version | 3D, scalable |
|---|---|---|
| Mapper's queue emptied in transitions | 14 of 48 | 48 of 48 |
| Latency max | 654 s | 0.81 s |
| Peak memory, front-end / mapper | 5.4 / 1.45 GB | 2.4 / 0.35 GB |
| Memory growth per 100 captures, front-end / mapper | +352 / +74 MB | +27 / +13 MB |

## Tools added (`backup/2026-11-30/mapping_tests/live3d`)

| Tool | What it is for |
|---|---|
| Runtime records and `analyse_runtime.py` (`runtime/runtime.md`, `.png`) | Per thread / process: busy share, backlog per pass and per transition, latency, growth with the flight. This is how "no backlog" is checked. |
| `run_jetson3d.sh`, `build_tarball.py`, `--preflight` | Running the same test on the Jetson and sending the results back |
| `remap3d.py`, `evaluate3d.py`, `video3d.py` | Mapper-only reruns; scoring against Pix4D and the mosaic drawn after the flight (never live); the live-mapping video |
| `bench_ba.py`, tiled synthetic field (`tile`), `LIVE3D_MEMDIAG` | Scaling tests: the dense adjustment's cost, a 4x larger field, memory diagnosis |
| `poses.npz` per run | 6-DoF poses (live and final) and points, for drawing the mosaic offline |

## Not changed

- **Detection and imagery:** the detector (`trail_rgb`, Mask R-CNN), radiometry and the RGB composite rendering.
- **Flight logic:** the transect gate, line rules, and partner rules (2 consecutive, up to 4 cross-line, 30% overlap).
- **Training and labelling:** unchanged.
- **Ground-truth tools:** `compare-mosaic` and the rest are unchanged.

## Open items

- **The scalable version has not run on the Jetson yet.** The tarball is rebuilt; `TILED=1` adds the 968-capture
  field.
- **The front-end's speed limit on the Orin** was ~1.27 s per mapped capture, i.e. ~5.5 m/s at 7 m capture spacing.
  Items 10, 12 and 13 should lower it, but by how much needs the Jetson run.
- **The final map after landing takes longer on a small flight:** 13 s vs 7.5 s on 0011 (desktop). On 968 captures it
  is ~60 s on the desktop, ~3.5 min estimated on the Orin.
- **XFeat on one channel instead of three:** matching -65%, extraction -44%, but 40-50% fewer cross-line inliers.
  Tested offline only, not adopted. 680 nm is not better than the composite's 645 nm and needs an extra band.
- **The detector's test-label score at the new input path** (bands downsampled before alignment) is not yet measured
  on the 282 labelled crowns. The Jetson summary measured the equivalent resized input: F1 0.803.
- **`docs/live3d_mapping.html`** describes the first version (before the worker threads and keyframes).
