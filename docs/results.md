# Key results (from the AER1515 project; details in ../live_detectree/CLAUDE.md)

## Crown detection (15 hand-labelled test frames of flight 0012, 282 crowns; flight 0012 never used in training)

| Model | Input | Test mask AP50 | Mask AP | Threshold (val) | P / R / F1 |
|---|---|---|---|---|---|
| detectree2 pretrained, no training | RGB composite | 0.765 | 0.415 | 0.45 | 0.630 / 0.762 / 0.690 |
| **trail_rgb** (fine-tuned) | RGB composite | **0.889** | **0.516** | 0.75 | 0.866 / 0.848 / **0.857** |
| trail_ms5 (fine-tuned, comparison) | 5-band composite | 0.860 | 0.487 | 0.75 | 0.826 / 0.826 / 0.826 |
| trail_rgb on the pipeline's own input | RGB composite rebuilt from raw at 871 x 640 | 0.884 | 0.519 | 0.75 | 0.867 / 0.833 / 0.850 |

- **Fine-tuning:** +0.12 AP50 over the pretrained model (paired bootstrap significant). This is the large gain.
- **680 / 900 nm as extra inputs do not help:** over three seeds each, the 5-band model equals the RGB one (AP50 -0.002,
  -0.010 to +0.005). Its 680 / 900 nm first-layer weights stay at 1-2% of the visible ones. So: segment on the RGB
  composite, and compute NDVI / PRI from all five bands inside the crowns.
- **Seed spread on the RGB composite:** 0.870-0.889 AP50, 0.467-0.516 mask AP.
- **YOLO11n-seg** (dropped): 22x fewer parameters but 0.05-0.08 AP50 lower.
- **The pipeline's own input (871 x 640) costs nothing measurable:** the test frames rebuilt from the raw captures
  through the onboard preprocessing at 871 x 640 score AP50 -0.004 (95% CI -0.007 to +0.001) and mask AP +0.003
  (-0.002 to +0.008) against the full-size image set (paired bootstrap). The detector already resized its input to
  640 px.
- `results/detection/comparison/` has every run side by side, and the test frame where they differ most
  (0012SET_IMG_0007: F1 pretrained 0.41, trail_ms5 0.71, trail_rgb 0.80 at both sizes) with one overlay per run.

## Jetson Orin Nano (15 W, JetPack 6.2.1, plain PyTorch FP32, 300 proposals)

- **Detection pipeline per capture:** read, reflectance, alignment, composite, detection, overlap removal, NDVI / PRI
  0.48 s, of which detection is 0.36 s. Crowns identical to the desktop's.
- **Online mapper front-end:**
  - 0.96 s per mapped capture with the two consecutive registrations inline; the capture's own work is ~0.65 s with
    them queued;
  - XFeat: 118 ms features, 74 ms matching per pair;
  - RANSAC: 82 ms per pair on the CPU.
- **Throughput:** captures 0.7-0.9 s apart are faster than the front-end; captures ~2 s apart keep up fully.
- **Board:** about 9.8 W while the GPU is busy; RAM peak 5.1-5.5 of 7.6 GB.
- These front-end numbers are the 2D pipeline's (full size, 2D RANSAC on every pair).

**Live 3D mapping, scalable version (flight 0011 in real time, 2026-11-30; `docs/jetson_live3d.md`):**
- Main thread (XFeat, detection, matching) ~0.86 s per mapped capture; prep ~65 ms and post ~135 ms on their own
  threads. Sustainable ground speed ~8 m/s at 7 m capture spacing (first live 3D version: ~5.5 m/s).
- Every queue emptied in every transition between passes (12 of 12); latency median / p90 / max 0.96 / 1.25 / 2.04 s.
- Mapper 14% busy; loop-closure checks at line ends 1.5-1.65 s, level over the flight.
- Peak memory: front-end 1.75 GB, mapper 0.13 GB.

## Online map: live 3D mapping (real-time desktop replays, `results/mapping/`)

Each flight replayed in real time by the package (`configs/replay_<flight>.yaml`), then compared with the Pix4D
orthomosaic (`trail results-mapping`). The 2D column is the earlier package's mapper (`backup/2026-11-30/`).

| Against Pix4D | 0011: 3D | 0011: 2D | 0010: 3D | 0010: 2D |
|---|---|---|---|---|
| Tree IDs / confident / seen once | 247 / 181 / 34 | 281 / 188 / 47 | 97 / 53 / 24 | 89 / 54 / 21 |
| Capture positions, median / p90 (m) | 1.53 / 5.56 | 2.78 / 9.02 | 2.77 / 3.94 | 1.91 / 13.98 |
| Pass offset (m) | 0.85 | 1.92 | 0.76 | 0.92 |
| IDs per mosaic crown, all / near nadir | 1.76 / 1.40 | 2.19 / 1.69 | 1.74 / 1.31 | 1.83 / 1.62 |
| Cross-pass sightings on different crowns, all / near nadir | 24.4 / 12.0% | 32.4 / 20.9% | 33.3 / 16.7% | 23.8 / 11.1% |
| Confident trees matched one-to-one (chance) | 54.0% (28%) | 42.6% | 45.3% (22%) | 53.7% |

- **On 0011, 3D beats 2D on every measure:** placement (p90 9.0 -> 5.6 m, pass offset 1.9 -> 0.85 m), splits
  (2.19 -> 1.76 IDs per crown), wrong cross-pass merges (32 -> 24%), one-to-one matches (43 -> 54%).
- **0010 is a small sample** (2 passes, 15-21 cross-pass pairs: one pair moves those shares by 5-7 points). 3D removes
  the 2D map's large placement errors (p90 14.0 -> 3.9 m).
- **Desktop runtime:** latency median / max 0.16 / 0.63 s on 0011; every queue emptied in every transition; final map
  13.8 s after the last capture.
- **The 0011 Jetson run's map** (scalable version): 252 trees, 1.70 IDs per crown, 11.9% cross-pass merges near
  nadir, but pass offset 1.60 m (`docs/jetson_live3d.md`: the mapper's arithmetic on the Orin).
- Map metrics move between near-identical runs (small differences flip a few loop-closure decisions), so compare
  mapper settings on the same messages (`remap`), and against the mosaic.

## Design choices tested and rejected (so they are not in the package)

| Choice | Result |
|---|---|
| SIFT / ORB instead of XFeat | 30-55% fewer registrations accepted, 7-17% more trees, fewer closures; ~5-8x slower on the Jetson's CPU |
| XFeat on the CPU | ~10x slower than on the Jetson's GPU |
| Fewer XFeat keypoints (4096 / 2048) | 20-30% fewer consecutive registrations accepted |
| Skipping turn frames (no pose) | 17-37% fewer loop closures, 6-10% more trees; they bridge neighbouring passes |
| Fragment absorption | more wrong merges, no gain against the mosaic |
| Per-line cross-line partners | more line pairs tied, but no better map |
| Distillation and two-branch 5-band models | no better than RGB fine-tuning |
| The 2D mapper (similarity registrations, 2D poses, GPS lag) | replaced by the live 3D mapper: worse placement and more splits on 0011 (table above) |
| XFeat on one channel (645 or 680 nm) instead of the composite's three | matching -65%, extraction -44%, but 40-50% fewer cross-line inliers; not tested on a live map |
| Periodic loop-closure checks every 10 s | the same map as line ends only, with 71% more closure time (off: `cross_every_s: 0`) |
| glibc `M_MMAP_THRESHOLD` against heap growth | stops the growth but costs +37% front-end CPU; `malloc_trim` every 10 captures instead |

## Checks of the live 3D package (2026-11-30)

The package was rebuilt from the research code (`backup/2026-11-30/mapping_tests/{mapper3d,live3d}`); the 2D mapper is
gone. Outputs are in `results/`.

| Check | Result |
|---|---|
| `remap` of the research version's saved 0011 runs (scalable; first version, every switch off) | trees, crowns, outlines, every pose and point bit-identical to the research code's remap |
| `replay` 0011 and 0010, real time | `trees.csv`, `crowns.csv`, outlines byte-identical to the research version's live runs (247 / 97 trees, 12 / 1 closures) |
| `remap` of the new 0011 run (same machine) | the run's map, poses and points exactly |
| `evaluate` trail_rgb, trail_ms5, pretrained | scores and test predictions byte-identical to the 2026-11-25 evaluation |
| `video` 0011 | the mapper re-run with the per-capture record reproduces the live map; 2460 frames, 10 fps |
| Smoke test, `trail bundle` | 30 captures (15 keyframes); the code-only tarball (5.8 MB) passes its preflight and runs the smoke test and `scripts/run_jetson.sh` from its extraction |
| `notebooks/results.ipynb`, run headless with nbconvert (2026-12-01) | every cell ran without an error; the replays again gave byte-identical 0011 / 0010 maps, and the video reproduced the live map (`results/results_executed.ipynb`) |

## Checks of the 2D package against the original project (2026-11-25, now in `backup/2026-11-30/`)

Every command was run in TRAIL and compared with the original scripts' results. Outputs are in
`backup/2026-11-30/results/`.

| Command | TRAIL | Original |
|---|---|---|
| `images` (raw set -> `data/images`) | all 424 frames of both sets bit-identical to the training images | - |
| `evaluate` trail_rgb | AP50 0.889, mask AP 0.516, threshold 0.75, F1 0.857 | same |
| `evaluate` trail_ms5, pretrained | 0.860 / 0.487; 0.765 / 0.415 | same |
| `predict` 0012 | 2559 crowns, byte-identical reference file | same |
| `preannotate`, `label-package` | identical polygons; the same 15 test / 27 trainval frames | same |
| `train` (final recipe, once) | AP50 0.876, mask AP 0.465, F1 0.852 | seeds: 0.870-0.889, 0.467-0.516, 0.841-0.857 |
| `calibrate` 0012 | band alignment within 0.55 px; yaw -8.0 deg, 2.35 cm/px from 91 pairs | -7.6 deg, 2.64 cm/px (kept) |
| `replay` 0012, real time | with the original runs' composite constants: identical. With the full-precision ones: 235 IDs, 15 closures, 158 confident, 13.5% / 3.4% | 237 IDs, 17 closures, 158 confident, wrong merges 8.4% / 2.5% |
| `replay` 0011, real time | with the original constants: identical. With the full-precision ones: 281 IDs, 27 closures, 188 confident, 11.3% / 2.4%, GPS lag -0.56 s | 270 IDs, 29 closures, 185 confident, 12.5% / 2.7%, GPS lag -0.50 s |
| `remap` of the original runs' messages | 0012 and 0011 maps identical to the original runs | - |
| `compare-mosaic` 0011 replay (full-precision constants) | positions 2.78 / 9.02 m, passes 1.92 m apart, 32.4% of cross-pass same-ID pairs on different crowns, 2.19 IDs per crown | 3.04 / 9.06 m, 1.80 m, 35.0%, 2.26 |
| `mosaic-crowns` | 183 crowns, 159 not cut | same |
| `register-mosaic` | 0011: 129 of 242; 0010: 15 of 40 | 0011: 130 of 242; 0010: 18 of 40 |

**Why the first TRAIL replays differed from the original ones, and the fix.**
- The front-ends produced identical crowns and registrations, and TRAIL's mapper reproduces the original maps
  exactly from the original runs' saved messages. So the code was the same; the inputs to the mapper were not.
- **Capture times.** A capture's time is the mean of the sunlight-sensor clock over its band files, and the files of
  one capture differ by up to 60 ms. TRAIL's raw folders hold all five band files, and the original mapper's data
  had four (no 680 nm). So every capture time moved by a few ms. That changes the GPS velocities (GPS-lag solve), the
  GPS-step weights and the 10 s check times. Small numerical differences then flip a few associations near their
  thresholds (0011: 275 trees instead of 270).
- **Message order** (0012 only). That run shared the GPU with a training run, so cross-line registrations reached the
  mapper later (69% before the next capture instead of 100%).
- **Fix:** the replay now reads only the bands the pipeline uses (528 / 570 / 645 / 900 nm): times, reading and
  parsing no longer depend on which other files are present (a bundle without 680 nm maps identically). The transect
  bearing reads one fixed band file per capture.
- With the fix, and the GPU to itself, both replays reproduce the original maps exactly with the original runs'
  composite constants. With the full-precision constants (next paragraph) they differ again, by the input
  sensitivity described below.

**Composite constants.** The gains and white points had been stored rounded to 4 decimals; the training images were
made with the full float32 values. Recomputed with the original scripts, they are now in `model.json` and each
flight's `meta.json` (one set for both code paths), which makes `trail images` bit-exact. In the online composite they
change 0.04% of the values by 1 level.

**How sensitive the map is to its input.** That 1-level change in 0.04% of the composite's values changed:
- crown scores in 75-84% of captures (by up to 0.035; 3064 -> 3063 crowns on 0011);
- the inlier count of 93-95% of the registrations, and the accept / reject decision of 9% (0011) and 15% (0012) of
  them. With 2-4% of the matches correct, RANSAC's outcome depends on every match, and many registrations sit near the
  acceptance limits.
- The maps then differ by: tree IDs 270 -> 281 (0011) and 237 -> 235 (0012); closures 29 -> 27 and 17 -> 15; the
  label-free wrong-merge proxy by up to 5 points; against the mosaic, positions 3.04 -> 2.78 m (median), cross-pass
  pairs on different crowns 35.0 -> 32.4%, IDs per crown 2.26 -> 2.19.
- So map metrics carry this much run-to-run noise. A difference between two mapper versions smaller than that is not
  evidence; compare them on the same front-end messages (`remap`), and against the mosaic.
- The mosaic registration is just as sensitive: with frame composites now identical to the original's, the remaining
  small differences (the rendered mosaic view, GPS poses from the raw tags) give 129 / 15 registered captures instead
  of 130 / 18.
