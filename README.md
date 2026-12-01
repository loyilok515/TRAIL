# TRAIL: Tree Recognition And Incremental Live mapping

TRAIL detects tree crowns in raw MicaSense RedEdge multispectral drone captures and builds a map of the trees during
the flight. It runs on an onboard Jetson Orin Nano.

**Per capture:**
- the five bands are corrected to reflectance and aligned;
- a Mask R-CNN delineates the crowns on an RGB composite;
- NDVI is computed over each crown, and PRI over each crown's sunlit foliage.

**Per flight:** a live 3D map. Each capture gets a 6-DoF pose, from GPS, the drone's attitude and XFeat feature
tracks between overlapping captures, refined by bundle adjustment. Loop closures between passes are decided at each
line end. Every tree gets one ID and a 3D position.

This package is the final, standalone version of the AER1515 project.
- **Results:** `docs/results.md`.
- **The 3D mapping:** `docs/live3d_changes.md` (every change from the earlier 2D mapper and why) and
  `docs/jetson_live3d.md` (the Jetson tests).
- **Research history:** every experiment and its numbers are in `../live_detectree/CLAUDE.md`.
- **The earlier package** (2D mapper), its results and the research tests: `backup/2026-11-30/` (gitignored).

### The onboard workflow (what a replay runs)

A replay is one process with four threads (the camera stand-in and the front-end's three stages) plus a separate
mapper process. On a live flight the camera's captures replace the replay thread; everything after it is the same.

```
+-------------------------+          +---------------------------------------------------------------------------+
| Camera / replay thread  | capture  | Front-end (owns the GPU), everything at 871 x 640                         |
|  releases each capture  | k (4 band|  prep thread (CPU):  TIFF tags (GPS, DLS attitude, irradiance), radiance  |
|  at its recorded time,  |  TIFFs)  |    -> area downsample -> band alignment -> RGB composite                  |
|  reads its band TIFFs   | -------> |  main thread (GPU):  XFeat features; transect gate (on a pass = mapped,   |
+-------------------------+          |    else localisation only); line; keyframe?; queue matching with the 1-2  |
                                     |    previous captures and (keyframes) up to 4 keyframes of other passes;   |
                                     |    Mask R-CNN on mapped captures                                          |
                                     |    whenever no capture is waiting: one queued pair, XFeat matching (GPU)  |
                                     |  post thread (CPU):  overlap removal -> NDVI / PRI per crown, save frame  |
                                     +-------------------------------------+-------------------------------------+
                                                                           | messages, in capture order: capture k
                                                                           | (crowns + its consecutive pairs'
                                                                           | matches); each cross-line pair's
                                                                           | matches; line done
                                                                           v
                                     +---------------------------------------------------------------------------+
                                     | Mapper process (CPU, 2 BLAS threads): 6-DoF poses, feature tracks, trees  |
                                     |  capture: check its pairs in 3D (essential matrix) -> tracks -> window    |
                                     |    bundle adjustment (12 captures) -> link its crowns through the poses   |
                                     |    -> tree IDs, 3D tree positions                                         |
                                     |  cross-line pair: checked in 3D, kept as loop-closure evidence            |
                                     |  line done: trial adjustment of the closing lines' pairs -> accept those  |
                                     |    that fit -> regional adjustment -> merge the trees they link           |
                                     |  end of flight: last closures, duplicates, final adjustment (line blocks) |
                                     +-------------------------------------+-------------------------------------+
                                                                           v
                 trees.csv / .geojson (ID, position, fused outline, NDVI, PRI, confidence), crowns, captures, pairs,
                 poses.npz (6-DoF poses, points), map stills, evaluation.md, runtime/runtime.md
```

**What it costs on the Jetson** (flight 0011, scalable version, 15 W; `docs/jetson_live3d.md`):

| | Orin |
|---|---|
| Main thread per mapped capture: XFeat 93 ms, detection 383 ms, matching ~85-100 ms per pair | ~0.86 s |
| Prep thread (radiance, alignment, composite) / post thread (overlap removal, NDVI / PRI, saving) | ~65 / ~135 ms |
| Mapper per capture message: median / max | 180 / 313 ms |
| Loop-closure check at a line end (level from capture ~140 on) | 1.5-1.65 s |
| Latency, capture -> its trees in the map: median / p90 / max | 0.96 / 1.25 / 2.04 s |
| Transitions between passes where every queue emptied | 12 of 12 |
| Peak memory: front-end / mapper | 1.75 / 0.13 GB |

- **The capture's own work runs first.** Pair matching waits in a queue and runs whenever no capture is waiting.
- **The mapper sees captures in order.** A capture's message leaves once its consecutive pairs are matched and its
  crowns are done.
- **The sustainable ground speed is about 8 m/s** at 0011's 7 m capture spacing (0.86 s of main-thread work per mapped
  capture). Faster passes build a short queue that clears in the turns: no backlog builds up over the flight.
- **The cost does not grow with the field:** loop closures adjust only the lines being closed, keyframe features are
  capped in RAM, and duplicate searches use a grid. A 968-capture synthetic field (0011 x 4, desktop at 4x real time)
  stayed bounded.

![Runtime of the 0011 replay on the Jetson, scalable version](docs/figures/live3d_runtime_0011SET_orin_scalable.png)

## Folder layout

| Path | What |
|---|---|
| `config.yaml` | **the configuration page**: every setting of every command, each with its default and a comment (no command-line flags) |
| `configs/` | pages for every run of `results/` and common tasks (`configs/README.md`) |
| `notebooks/results.ipynb` | runs the commands that make each part of `results/`, and shows it |
| `trail/` | the Python package; `python -m trail <command>` |
| `trail/core/` | MicaSense TIFF parsing, radiometry, alignment, composites, camera geometry, Mask R-CNN inference, overlap removal, XFeat (vendored, Apache-2.0) |
| `trail/data/` | `calibrate` (a new flight), `images` (composite image sets) |
| `trail/labelling/` | pre-annotations, label packages for CVAT |
| `trail/training/` | fine-tuning, evaluation on the test labels (also on the pipeline's own input), per-flight prediction |
| `trail/mapping/` | the onboard pipeline: replay, front-end, mapper (3D), bundle adjustment, outputs, evaluation, runtime, video, mosaic |
| `trail/groundtruth/` | the Pix4D orthomosaic as ground truth: crowns on the mosaic, capture registration to it, map comparison |
| `trail/results/` | the scripts that assemble `results/` (`results-detection`, `results-mapping`) |
| `trail/bundle.py` | the Jetson test: code-only tarball, data manifest, preflight, results zip |
| `scripts/` | `run_jetson.sh` and `JETSON_TEST.md` (the Jetson test), `EXPECTED_DATA.json` (made by `trail bundle`) |
| `docs/` | results, the 3D mapping's changes and Jetson tests, figures |
| `data/` | gitignored inputs, below |
| `data/flights/<flight>/` | `raw/`: **the raw image set**, MicaSense captures as on the SD card (five bands; 0010-0012: the 424 captures at mission altitude); `calib/` (maps.npz, meta.json, camera.json); `reference/` (offline crowns) |
| `data/labels/` | hand labels (COCO): trainval (27 frames, 444 crowns), test (15 frames, 282 crowns), split, labelling rules |
| `data/images/` | the preprocessed image sets, made from the raw set by `trail images`: `rgb/` (the detector input), `ms5/` (5-band, comparison study), `manifest.csv`. Bit-identical to the images the models were trained and tested on |
| `data/mosaic/` | the ground truth: Pix4D orthomosaic bands of flights 0010 / 0011, its crowns, capture-to-mosaic registrations |
| `models/` | `pretrained/` (detectree2 250312_flexi, the fine-tuning start), `trail_rgb/` (the final detector), `trail_ms5/` (5-band comparison model); weights gitignored |
| `results/` | gitignored: everything the commands write (below) |
| `backup/2026-11-30/` | gitignored: the earlier package (2D mapper), its results, the research tests (`mapping_tests/`) and the tarballs |

## Setup

- **Desktop:** Python 3.10+, PyTorch with CUDA, detectron2, detectree2 (training and pre-annotation only), pycocotools,
  opencv-python >= 4.5 (USAC), numpy, rasterio, matplotlib, PyYAML, ffmpeg (video). The development environment was
  conda `detectree2` (`~/miniconda3/envs/detectree2`); Jupyter for the notebook.
- **Jetson (replay only):** JetPack 6, NVIDIA's PyTorch, detectron2 from source, pycocotools, opencv-python >= 4.5,
  numpy, PyYAML. The replay needs no scipy, shapely, pyproj, rasterio or exiftool: TIFF tags, UTM and the bundle
  adjustment are implemented in the package.

## The configuration page

Run commands from this folder: `python -m trail <command>` reads `config.yaml`; `python -m trail <command> -c
configs/<page>.yaml` reads another page.
- Each section belongs to one command. A key a page leaves out takes its default; `config.yaml` writes every key at
  its default, with a comment, so it doubles as the reference.
- A page only needs what differs from the defaults (see `configs/`). It does not inherit from `config.yaml`, so a
  replay page repeats its flight's `flight_settings`.
- Nested settings merge key by key (e.g. `flight_settings`, `label_package.parts`); set an entry to `null` to drop a
  default part.
- **Unknown keys are an error**, with the closest valid name suggested, so a typo cannot fall back to a default.
- Relative paths are relative to this folder, wherever the page lives (or to a top-level `root:`).
- Mapping settings: `mapping` < `flight_settings: <flight>`. For example, 0011SET takes its passes from the direction
  of travel, and 0010SET is mapped with the camera mount fitted on 0011. Settings in pixels are full-size values,
  scaled to the pipeline's image size. A replay records every setting it used in `run_info.json`.

## Input data: a flight of raw MicaSense captures

One folder per flight with the camera's files `IMG_xxxx_<band>.tif`, in any layout (the SD card's `000/`, `001/` is
fine). All radiometric and geometric constants come from the TIFF metadata:
- black level, gain, exposure, vignetting, radiometric calibration;
- lens model;
- sunlight-sensor irradiance and attitude;
- GPS;
- the sunlight sensor's millisecond clock.

Our camera's band files are `_1` 528, `_2` 645, `_3` 570, `_4` 680 and `_5` 900 nm; the band of each file is read
from its tags. The replay reads only the four bands it uses (680 nm only feeds the 5-band image set), so a flight
copied without `_4` maps identically.

## Workflow

Everything starts from the raw captures:
- **Training:** raw set -> `images` (preprocessing: reflectance, alignment, composites) -> `data/images` -> labels ->
  `train` -> `evaluate`.
- **Mapping:** raw set -> `replay`. The replay releases each capture's raw TIFFs at its recorded time, and the
  front-end preprocesses that capture as it arrives (the same steps, at 871 x 640), then detects, matches and maps.
  No stored image is used.

| Step | Command | Config section | Output |
|---|---|---|---|
| 1. Calibrate a new flight | `calibrate` | `calibrate` | `data/flights/<flight>/calib/` |
| 2. Composite image sets | `images` | `images` | `data/images/{rgb,ms5}/`, `manifest.csv` |
| 3. Pre-annotate frames | `preannotate` | `preannotate` | `results/preannotate/<model>_<input>.json` (COCO) |
| 4. Label package for CVAT | `label-package` | `label_package` | `results/label_package/<part>/`: display images, frame list, COCO pre-annotations |
| 5. Train | `train` | `train` | `results/training/<name>/model/` (model.pth, config.yaml, model.json) |
| 6. Evaluate on the test labels | `evaluate` | `evaluate` | `results/detection/evaluation/<model>/` |
| 7. Reference crowns of a flight | `predict` | `predict` | `results/predict/<model>/<flight>/`; with `reference: true` also `data/flights/<flight>/reference/crowns.json` |
| 8. Map a flight (replay) | `replay` | `replay`, `mapping`, `flight_settings` | `results/mapping/<flight>/` |
| 9. Runtime of a run | `runtime` | `runtime` | `<run>/runtime/runtime.md`, `.json`, `.png` (also written at the end of every replay) |
| 10. Video | `video` | `video` | `<run>/video/live_mapping.mp4` + stills |
| 11. Mosaic of a run (after the flight) | `mosaic` | `mosaic` | `<run>/mosaic/ortho.tif`, `ortho_preview.jpg` |
| 12. Ground truth (0010 / 0011) | `mosaic-crowns`, `register-mosaic`, `compare-mosaic` | `groundtruth` + one per command | `results/groundtruth/` |
| 13. Results | `results-detection`, `results-mapping` | `results` | `results/detection/comparison/`, `results/mapping/` |
| Jetson test | `bundle`, `preflight`; `scripts/run_jetson.sh` | `bundle` | `dist/trail_<date>_code.tar.gz` |

Also:
- `remap`: reruns only the mapper on a replay's saved messages and matches, with the page's mapping settings (a quick
  way to try mapper settings; on the machine that made the run, its own settings give its map exactly).
- `evaluate-map`: rewrites a run's `evaluation.md`.

**The three flights in `data/flights` are ready to replay:** they are calibrated, their reference crowns are made, and
the model is trained. To map flight 0011:

```bash
python -m trail replay -c configs/replay_0011SET.yaml    # ~9 min in real time -> results/mapping/0011SET
python -m trail video  -c configs/replay_0011SET.yaml
```

Keep `mapping.speed: 1` (real time) for results. At `speed: 0` all matching runs after the last capture, so every loop
closure is decided at the end and the map differs. It is meant for smoke tests (`configs/smoke.yaml`).

**A new flight from the same camera** (`configs/new_flight.yaml`):
1. Put its captures under `data/flights/<name>/raw/` (or point `calibrate.raw` at them).
2. Set `flight: <name>` in the page.
3. Run `calibrate`, then `replay` and `video`.

`calibrate` estimates:
- band alignment;
- composite constants (`composite: model` for the same camera, `match` for another one);
- the camera's yaw offset relative to the sunlight sensor;
- the ground resolution (the canopy plane).

The camera's pitch / roll mount (`mapping.mount_pitch_deg`, `mount_roll_deg`) was fitted on this camera's flights; a
different mounting needs a new fit.

**A new site** (`configs/labelling.yaml`, `train_rgb.yaml`):
1. Run `calibrate` and `images` for its flights.
2. Run `preannotate`, then `label-package`.
3. Label in CVAT (the import steps are in `trail/labelling/package.py`), and export COCO 1.0 into `data/labels`.
4. Run `train`, `evaluate`, then `predict`.

**The comparison study** (5-band input): `configs/train_ms5.yaml` trains the same recipe on the 5-band composite and
pairs it against `trail_rgb`. The shipped `trail_ms5` is that model.

## Results (`results/`, made by `notebooks/results.ipynb`)

| Part | Commands (pages in `configs/`) | Output |
|---|---|---|
| Crown detection | `evaluate` (`evaluate_models.yaml`, `evaluate_pipeline_input.yaml`), `results-detection` | `results/detection/evaluation/<run>/`: scores, per-frame table, overlays; `results/detection/comparison/`: every run side by side, the test frame where they differ most |
| Tree maps vs the Pix4D mosaic | `replay` (`replay_0011SET.yaml`, `replay_0010SET.yaml`), `results-mapping`, `video` | `results/mapping/<flight>/`: the run, `mosaic_comparison/`, `mosaic/`, `runtime/`, `video/` (0011); `results/mapping/summary.md` |

Detector runs compared: the pretrained detectree2 model, `trail_rgb` (the final detector), `trail_ms5` (5-band), and
`trail_rgb` on the pipeline's own 871 x 640 input.

**Can every result be recreated from scripts? Yes, for everything computed,** given `data/` and the weights in
`models/`:

| Result | Script | Exact? |
|---|---|---|
| `data/images` | `trail images` | bit-identical |
| `data/flights/*/calib`, `reference` | `trail calibrate`, `trail predict` (`reference: true`) | yes |
| `data/mosaic/crowns.geojson`, `registration_*.csv` | `trail mosaic-crowns`, `register-mosaic` | yes |
| `models/trail_rgb`, `trail_ms5` | `trail train` | no: unseeded, GPU non-determinism (test AP50 0.870-0.889 over seeds). Keep the weights |
| `results/detection/*` | `trail evaluate`, `trail results-detection` | yes, for the same weights |
| `results/mapping/*` | `trail replay`, `trail results-mapping`, `trail video` | the same map within run-to-run noise (message timing); `remap` reproduces a run exactly on the same machine |
| Jetson runtime | `scripts/run_jetson.sh` on the Jetson | only on the Jetson |

**Not recreatable; keep them and back them up outside git:** the raw captures (`data/flights/*/raw`), the hand labels
(`data/labels`), the Pix4D mosaic bands (`data/mosaic/bands`), the pretrained detectree2 weights
(`models/pretrained`), and the trained weights.

## The Jetson test

`python -m trail bundle` writes `dist/trail_<date>_code.tar.gz`: the package, pages and `scripts/`, plus
`scripts/EXPECTED_DATA.json`, a manifest of the flight data and model the run needs. The data is not in the tarball:
it is copied on the Jetson from an earlier extraction, and `python -m trail preflight` checks it against the
manifest. On the Jetson, `scripts/run_jetson.sh` runs the test:
- it drops another environment's torch from `LD_LIBRARY_PATH` and clears `PYTHONPATH`;
- runs the preflight, then flight 0011SET in real time with tegrastats;
- writes the runtime analysis and a results folder + zip to send back.

The steps are in `scripts/JETSON_TEST.md`, with the earlier tarballs and the torch export issue.

## The pieces

**Composites.** The detector reads the **RGB composite**: 528 / 570 / 645 nm as B / G / R (there is no true blue band),
rendered like a camera photo.
- Reflectance comes from the sunlight-sensor irradiance.
- White balance is on bare ground (each band divided by its median over NDVI < 0.1).
- One white point (the 99.5th percentile) and sRGB.

The **5-band composite** adds 680 / 900 nm in the same rendering. It is kept for the comparison study only: a 5-band
model was no better than the RGB one over three seeds.

Both use one set of constants per flight (`calib/meta.json`; for our camera the model's own, `model.json`), in two code
paths:
- `trail images`, precise: float64 radiance, float remap tables, the exact sRGB curve. This is the arithmetic of the
  scripts that made the training images, which it reproduces bit for bit.
- The replay's front-end, fast: fixed-point remap tables and an sRGB lookup table, at the pipeline's 871 x 640
  (radiance at full size, then an area downsample per band). The full-size fast path is within 1 level of the precise
  path on ~7% of the values. On the Jetson, with this path from raw and 300 proposals, trail_rgb scored test F1 0.858
  at full size (0.857 on the training images, 1000 proposals) and 0.803 vs 0.798 at 871 x 640 against full size.

**Detector.** `trail_rgb` is Mask R-CNN R-101 FPN, fine-tuned from detectree2's tropical / urban tree-crown model on
16 hand-labelled frames.
- Validated on 11 frames, tested on 15 frames of a separate flight: mask AP50 0.889, F1 0.857 at threshold 0.75.
- Overlap removal leaves each pixel to one crown.
- On the Jetson: 0.36 s per capture at 15 W, 300 proposals.

**Labelling.**
- `preannotate` runs the pretrained model at 640 px and writes crowns >= 0.3 as polygons (simplified by 1 px).
- `label-package` picks frames at least 20 m (test) or 12 m (train / val) apart, so labels do not repeat trees. It
  writes contrast-stretched display images rebuilt from raw, and pre-annotations for the train / val part only (test
  frames are drawn from scratch).
- The labelling rules are in `data/labels/LABELLING.md`: whole outer crown outlines, including crowns cut by the
  frame edge.

**Training and evaluation.**
- Recipe (`train`): one stage, nothing frozen, from detectree2's 250312_flexi weights.
  - Input: 640 px short side.
  - Augmentation: rotation 0-360 deg, both flips, scale 544-736 px, random 512 px crop, brightness / contrast.
  - Optimiser: SGD, LR 3.389e-4, 2 images per batch.
  - Stopping: validation mask AP50 every 400 iterations, stop after 8 evaluations without improvement; the best
    checkpoint is kept.
  - It then picks the operating threshold on validation and writes it to `model.json`.
- `evaluate` scores every detection (mask AP50 / AP, 101-point COCO), then P / R / F1 after overlap removal at the
  threshold with the best validation F1.
  - Each test label set gets 95% bootstrap intervals over frames, a paired bootstrap against another model, and
    overlays (matched green, false red, missed yellow).
- `evaluate` with `pipeline_scale: 0.6941` scores a model on the pipeline's own input instead: the frames rebuilt
  from the raw captures through the onboard preprocessing at 871 x 640, scored at the labels' size
  (`configs/evaluate_pipeline_input.yaml`).
- `predict` runs a model on every capture of a flight (1000 proposals, as the evaluation). The replay's
  `evaluation.md` compares its crowns with these (resized to the run's image size).

**Mapping (live 3D).** `trail/mapping/`; every change from the 2D mapper and why: `docs/live3d_changes.md`.
- **Front-end** (`frontend.py`): three stages on three threads.
  - prep (CPU): radiance at full size, area downsample to 871 x 640, alignment, RGB composite.
  - main (GPU): XFeat features, transect gate and lines, keyframes, partners, Mask R-CNN; queued pair matching
    whenever no capture is waiting.
  - post (CPU): overlap removal, NDVI / PRI, saving the frame and masks.
  - Pairs are matched only (XFeat, keeping keypoint identities); the mapper checks them.
- **Keyframes:** a capture is a keyframe when its footprint overlaps the last keyframe's by less than 60%, or a new line
  starts (every 2nd capture on 0011). Every capture is matched to its 1-2 previous captures. Only keyframes keep their
  features and queue loop-closure pairs, and at most 100 keyframes' features stay in RAM (the rest on disk).
- **Mapper** (`mapper.py`, a separate process): 6-DoF pose per capture.
  - Prior: the GPS tag and the drone's DLS attitude x the camera's fixed mount (pitch +10.15, roll -2.09 deg).
  - Each pair checked in 3D: matches gated around the current poses' prediction, essential-matrix RANSAC (USAC), a
    failed pair checked again around a 2D similarity. Accepted inliers become feature tracks.
  - Sliding-window bundle adjustment per capture (12 captures); canopy surface from the points.
  - Trees are 3D points triangulated from their crowns; crown outlines are projected at their tree's height. Crowns
    are linked through the poses, shifted by the pair's own matches near each crown.
- **Loop closures, at each line end:** the pending pairs of each line pair go into a trial adjustment over the lines
  being closed (the rest of the map held). Pairs whose observations then fit (median <= 2.5 px) are accepted, the
  region is adjusted, and the trees they link are merged. At the end of the flight: the last checks in batches of 6
  lines, duplicates merged, the final adjustment swept over blocks of 3 lines, overlapping trees removed.
- **Confidence:** trees get a confidence flag (enough sightings, detected in enough of the captures that saw them).
- **Outputs:**
  - CSV / GeoJSON per tree (position, fused outline, NDVI, PRI, confidence), per crown sighting and per capture;
  - the 6-DoF poses and points (`poses.npz`), map stills, `evaluation.md`, `runtime/runtime.md`.
  - The mosaic and the video are drawn after the flight (`trail mosaic`, `trail video`), never live.
- **Scalability switches** (`mapping` in `config.yaml`; each off gives the first live 3D version):
  - `scale`, `cpu_worker`, `keyframes` / `kf_ram_max`;
  - `closure_region`, `final_adjust`, `final_batch_lines`, `grid_search`;
  - `malloc_trim_every`, `cross_every_s`.

**Ground truth.** A Pix4D orthomosaic of flights 0010 / 0011 (no mosaic exists for 0012).
- `mosaic-crowns` renders the mosaic as an RGB composite, matched in brightness to the training images. It runs the
  model on frame-sized tiles with 300 px overlap: 183 crowns, 159 not cut by the mosaic's edge.
- `register-mosaic` registers each capture (XFeat) to the view rendered from the mosaic at its GPS pose. This gives
  reference poses independent of the mapper: 127 of 242 captures on 0011, 16 of 40 on 0010. Captures over bare ground
  or outside the mosaic do not register.
- `compare-mosaic` scores a run:
  - capture positions after one robust similarity for the flight, the offset between passes, and the error of
    consecutive motion;
  - tree IDs, with every sighting projected with its registered pose onto the mosaic crown it lies on. It reports how
    often one ID covers several crowns (merges) and how many IDs share one crown (splits), against the noise floor of
    consecutive captures;
  - a figure of the map on the mosaic.
- `data/mosaic` ships the crowns and registrations used in the project. `configs/groundtruth_rebuild.yaml`
  rebuilds and uses TRAIL's own; the numbers agree within the registration's noise.

## Known limits

- Absolute PRI on these flights is biased: 528 nm reads 3-5x low and 570 nm ~3x high. Only differences between trees
  are meaningful until the band calibration is checked.
- Trees are still split across passes, though less than with the 2D mapper: 1.70 IDs per mosaic crown on 0011 (2D:
  2.19), and 12% of near-nadir cross-pass sightings on a different crown (2D: 21%).
- The Jetson places the passes worse than the desktop (pass offset 1.6 m vs 0.9 m on 0011), from the mapper's
  arithmetic there (OpenCV 4.11 vs 5.0, BLAS), not its input: the Jetson's own messages remapped on the desktop give
  the desktop's placement (`docs/jetson_live3d.md`).
- The front-end's main thread is the limit: ~0.86 s per mapped capture on the Jetson (detection ~45%, matching ~43%),
  about 8 m/s at 7 m capture spacing. The next levers are a faster detector (TensorRT / FP16) and cheaper matching.
- The final map takes ~42 s on the Jetson after the last capture (the line-block sweep).
- `transect_yaw: null` reads the whole flight's yaws before the replay (a stand-in for the mission plan). Give the
  mission bearing for a live flight.
- Map metrics are noisy: small differences in the front-end's output flip a few loop-closure decisions. Compare mapper
  settings on the same messages (`remap`), and against the mosaic.
