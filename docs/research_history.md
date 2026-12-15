> Copied from `live_detectree/CLAUDE.md` on 2026-12-14, when `live_detectree` was deleted. Paths it names outside TRAIL no longer exist.

# live_detectree

AER1515 project: detect tree crowns frame by frame in raw MicaSense RedEdge multispectral drone images, aiming at
onboard processing on a Jetson Orin Nano (the camera takes about 1 frame/s). Builds on detectree2 (Mask R-CNN) in
`../detectree2`. Plan doc (claude.ai, owned by the account that created it; not readable from every login), with the benchmark design,
results and the per-crown pipeline: https://claude.ai/artifact/EM2pAZmprhhkStK5yWHh12. Report doc (results, dataset
preparation with E, architectures, training, losses, evaluation, onboard pipeline with equations):
https://claude.ai/artifact/9tVYJPKXvtyEp4n8jrdFSB

**Final version: `../TRAIL`** (Tree Recognition And Incremental Live mapping, 2026-11-25), a standalone package with
one configuration page. This folder remains the research history; see "TRAIL: the final package".

## Goal: per-crown vegetation health points (replaces K-means in sif_analyser)

End goal (user, 2026-11-13): an online 2D map with the coordinates of every tree, built during the flight; the image
scale is first estimated from tree height (camera-to-canopy distance = altitude above home - tree height). Dark
(shaded) crowns must be detected too: post-processing filters them by sunlit fraction for PRI, but they still anchor
tree tracking / mapping. See "Tree mapping: GPS and attitude accuracy".

The existing onboard code, https://github.com/loyilok515/sif_analyser (`micasense_analyser.py`; no local clone),
captures the five bands over the camera's HTTP API, computes NDVI and PRI per pixel, runs K-means on the pixel
coordinates of "stressed" pixels and sends the lowest-mean cluster centres as lat/lon over serial. K-means clusters are
not tied to trees, and k is fixed, so the points are unreliable. The plan is to segment tree crowns and report one point
per crown instead.

Per capture, within the ~1 s capture interval on the Jetson Orin Nano:

1. **Capture**: raw 16-bit TIFFs of the five bands, plus GPS and DLS attitude (as in `sif_analyser`).
2. **Correct**: radiance (black level, vignetting, row gradient, gain/exposure) and DLS normalisation to
   reflectance-like values; undistort and align every band with the fixed per-band remap tables from
   `prep_frames.py` (`frames/prep_report.json`), so no per-frame ECC.
3. **Segment crowns**: R2b (R2's Mask R-CNN recipe retrained on input E; current model since 2026-11-11), 640 px
   short side; same network as R2, which fits the Jetson budget (see "Onboard timing"; R2b itself measured 0.48 s per
   capture on the Orin Nano, 2026-11-12). The onboard code still runs R2 on A (see Open work).
4. **Post-process crowns** (see "Post-processing in use"): score cut-off inside the model, tidy each mask (needed for
   YOLO), then `crown_postprocess.clean_masks` (mask NMS + pixel ownership), so each pixel belongs to at most one crown.
5. **Per-crown indices** from reflectance: NDVI = (R900 - R645) / (R900 + R645) over **all** the crown's pixels, plus
   its vegetated fraction (NDVI > 0.3), so dead or defoliated crowns show as low NDVI; PRI = (R528 - R570) /
   (R528 + R570) over the crown's **sunlit vegetation** pixels only (NDVI > 0.3 and 900 nm reflectance above the frame's
   Otsu threshold), because shade shifts PRI more than trees differ. Report mean, median and spread, sunlit fraction,
   crown area in m2, model confidence, edge flag; flag crowns under ~30% sunlit as unreliable for PRI. Absolute PRI is
   biased until the 528 / 570 nm calibration is checked (see Data).
6. **Geotransform** each crown centroid to lat/lon with `sif_analyser`'s attitude-aware `build_geo` / `pixel_to_gps`,
   adapted to the undistorted, cropped frame (focal length from `K_new`, crop offset from `prep_report.json`).
7. **Points of interest**: crowns whose NDVI / PRI fall in the stress windows. Consecutive frames overlap ~80%, so the
   same tree appears in ~4-5 frames: merge observations within a few metres, preferring crowns that do not touch the
   frame edge. Send over serial in `sif_analyser`'s NMEA-like format (`img_lat,img_lon,img_alt,lat1,lon1,...*CS`) and
   save CSV / GeoJSON.

Issues found in `sif_analyser` to fix on the way:
- **Band map**: EXIF in all 503 captures of flights 0010-0012 says file `_2` = 645 nm and `_3` = 570 nm; the script
  assumes `_2` = 570 and `_3` = 645, so its PRI uses 528/645 nm and its NDVI uses 570 nm as red. Check one live
  capture's TIFF tags (CentralWavelength / BandName) and read the band map from metadata instead of hard-coding it.
- Indices are computed from raw digital numbers (no radiometric correction), which biases NDVI and especially PRI.
- Alignment is a per-capture Euclidean ECC on a centre crop; the fixed homographies here are faster and more accurate.

## Environment

- Python: `~/miniconda3/envs/detectree2/bin/python` (detectree2, detectron2, rasterio, pyproj, ultralytics). GPU: RTX 4070.
- XFeat: https://github.com/verlab/accelerated_features cloned at `../accelerated_features` (commit e92685f,
  2026-11-22, weights included). `kornia` 0.9.2 was added to the detectree2 env for its LighterGlue matcher; torch was
  unchanged (2.7.0+cu128).
- Raw data: `../detectree2/datasets/{0010SET,0011SET,0012SET,Mosaic}`; band metadata in `outputs/frames_meta.json`.
- **Shared machine account**: other people run their own tmux sessions on the default tmux server, and one of them
  restarts it. Run long jobs on the separate server: `tmux -L aer1515 new-session -d -s <name> "<cmd>"`, attach with
  `tmux -L aer1515 attach -t <name>`. Never touch the default server's sessions.
- CVAT (labelling) runs in Docker at http://localhost:8080; tasks `trainval` (id 6) and `test` (id 7). Export
  server-side with `cvat.apps.dataset_manager.task.export_task(<id>, <zip>, format_name="COCO 1.0")` via
  `docker exec cvat_server ... manage.py shell`.
- The repo is not under git. Record new work directly in this file (from 2026-11-10; the earlier staging file
  `CLAUDE_ES.md` was merged in on 2026-11-09 and no longer exists).

## Data

- Bands in stack order 528, 570, 645, 680, 900 nm. Raw file suffixes `_1.._5` are 528, 645, 570, 680, 900 (not
  wavelength order).
- `frames/` (from `prep_frames.py`): 424 aligned frames, 1255x922 px, ~3.3 cm/px, all on one pixel grid. Options:
  A pseudo-RGB (R=645, G=570, B=528; no true blue band), B false colour (900/680/570), C 900 nm, D all 5 bands (TIFF).
  A / B / C are channel picks (`EXPORTS`, BGR order) of the same 8-bit stack saved as `frames/D/*.tif`, so a new
  combination sliced from `frames/D` is identical to what `prep_frames.py` would write.
- 8-bit scaling is global (per band, 0.5th-99.5th percentile over 15 random frames per flight), so frames are
  comparable but dark where there is no bare ground: vegetation sits at ~10-20 of 255 (the labelled val and test frames
  average ~18 in A; flight means 0010 54, 0011 33, 0012 18). On a test frame the 1st-99th percentile spans 54 / 54 / 31 /
  22 / 158 levels at 528 / 570 / 645 / 680 / 900 nm, so red and 680 nm are coarsely quantised. The 16 training frames
  are brighter (band means 71 / 71 / 62 / 60 / 124, std 51-77: bright ground).
- One 8-bit level in reflectance (from `prep_report.json` lo / hi, (hi - lo) / 254):
  - 528 nm: 0.00027 (range 0.0027-0.0721); 570 nm: 0.00270 (0.0196-0.7049); 645 nm: 0.00177 (0.0069-0.4556);
    680 nm: 0.00130 (0.0039-0.3330); 900 nm: 0.00079 (0.0536-0.2548).
  - The float reflectance stack (before rounding) is not stored (~23 MB per capture for 5 bands). It is recomputed
    from the raw TIFFs by `prep_frames.aligned_stack` (as `make_band_combos.py` and `figure_preprocessing.py` do) and
    per capture onboard.
- E and F (`scripts/make_band_combos.py outputs/frames_meta.json ../detectree2/datasets frames`; settings
  `frames/band_combos.json`, check figure `frames/qa/band_combos.jpg`; same pixel grid, hand labels apply unchanged):
  - **E** = A's bands tone-mapped like a camera photo: white-balanced on bare ground (each band / its median over
    NDVI < 0.1), one white point for all three bands (99.5th percentile of the balanced values = 1.49), no black
    offset, sRGB gamma; built from the float stack (its 8-bit version matches `frames/D` within 1 level). Crowns much
    brighter than in A, still blue-green (528 and 570 nm are both green).
  - **F** = R 680, G 570, B 528 nm with A's 8-bit scaling (a channel pick of `frames/D`; differs from A only in red).
- G and H (`scripts/make_bright_frames.py`, same arguments; `frames/bright_frames.json`, `frames/qa/bright_frames.jpg`):
  A's colours, brighter. **G** = frames/A x 3.592 (rounded, clipped: 8.1% of pixels, mostly bare ground). **H** = the
  float stack in A's per-band scaling x 3.752, then sRGB (8.3% clipped before the curve). Both gains map the 99.5th
  percentile of the hand-labelled crowns of the 27 trainval frames to white (no test frames used).
- **E5** (`scripts/make_e5_frames.py`, same arguments; `frames/e5_frames.json`; 2026-11-12): E plus 680 and 900 nm as a
  5-band uint8 TIFF in stack order (528, 570, 645, 680, 900 nm), the input of R4 on E. Bands 1-3 = frame E exactly (0
  levels); 680 / 900 nm get E's rendering with their own bare-ground gain (4.57 / 5.96) and white point (1.52 / 1.52,
  99.5th percentile; a shared one would clip sunlit 900 nm), sRGB. ~0.2% of pixels clip per band; mean levels 104 / 99 /
  79 / 70 / 183. Rebuilt from raw with the Jetson code path (lookup-table sRGB): within 1 level.
- **Band calibration is inconsistent across bands** (reflectance-like, 20 sampled frames): bare ground (NDVI < 0.1)
  medians 0.049 / 0.47 / 0.30 / 0.23 / 0.17 and vegetation (NDVI > 0.5) 0.008 / 0.065 / 0.023 / 0.012 / 0.115 at 528 /
  570 / 645 / 680 / 900 nm. Real soil is roughly flat or rising from 530 to 900 nm, so 528 nm reads ~3-5x low and 570 nm
  ~3x high: PRI (528 vs 570) is biased; check the DLS / radiometric calibration of these two bands before trusting
  absolute PRI.
- Split (`train/split.json`, copied to `train_manual/`): test = flight 0012SET (separate area); val = western 25% of
  0010/0011; train = the rest minus a 30 m buffer.
- `label_package/`: hand labels exported from CVAT (`*/labels_coco.json`, COCO 1.0, file names end in `.png`).
  trainval: 27 frames, 444 crowns (16 train / 11 val frames), corrected from 352 zero-shot pre-annotations
  (`preannotations_coco.json`). test: 15 frames, 261 crowns, drawn from scratch (`label_package/LABELLING.md`);
  `test/labels_coco_audited.json` adds 21 crowns the labelling missed, chosen by the user from the label audit
  (14 cut by the frame edge, 7 inside; 2026-11-13) = 282.
  `eval_val/val_labels.json` = the 11 val frames (200 crowns; same frames as `train_manual/coco_A_val.json`).
  `yolo_y2/A` train = 142 frames: 126 with R2 pseudo-labels (`train_manual/pseudo_R2.json`, 1359 crowns) + the 16
  hand-labelled ones; its val / test are hand labels.
- Label images (`label_package/*/images/`, from `make_label_images.py`: option A, per-frame stretch with the high end
  over vegetation, Lanczos, same pixel grid) are display-only: training and scoring swap the CVAT file name for
  `frames/<opt>/<name>`. `score_test.py` draws overlays on `<labels dir>/images/<name>` if it exists, else on
  `frames/A`: `eval_test/*/overlays` are bright, `eval_val/*/overlays` dark (no `eval_val/images/`); scores are the same.

## Preprocessing: raw capture -> model input (checked against the code 2026-11-10)

1. `prep_frames.py`, once for all flights: keep captures within 8 m of the flight's highest altitude (424 of 503);
   radiance per band L = V(r) x R(y) x (DN - black) / (gain x exposure) x a1 / 2^bits (vignetting polynomial, row
   gradient, all constants from each TIFF's EXIF); reflectance-like = pi L / E (E = flight-median DLS irradiance per
   band; no panel). Alignment to 900 nm: per flight, ECC homography per band on gradient images (4-level pyramid) for
   the 8 most textured captures of the middle 80% of the flight, element-wise median; undistortion (`K_new` from
   `getOptimalNewCameraMatrix`, alpha 0) and homography folded into one bilinear remap per band; one crop valid in
   every band and flight (1255x922). 8-bit: global per-band 0.5-99.5% stretch (see Data) to 1-255; exports A / B / C
   (PNG, BGR order) and D (5-band uint8 TIFF), `manifest.csv`, `prep_report.json`, `qa/align_before_after.png`.
   `make_band_combos.py` adds E / F from the same stack.
2. Labels: `frames_zeroshot.py label` (R0 at 640 px, polygons simplified 1 px) -> `make_label_package.py` (frame
   centres >= 20 m apart for test, >= 12 m for trainval; pre-annotations >= 0.5 for trainval only) ->
   `make_label_images.py` (display images) -> CVAT -> COCO 1.0 export (`label_package/*/labels_coco.json`).
3. Mask R-CNN training (`train_frames.py`): split from `split.json` (made once from `manifest.csv`: UTM 17N easting);
   COCO filtered to train / val frames, `file_name` swapped to `frames/<opt>/<name>` -> `train_manual/coco_<opt>_*.json`.
   detectree2's `FlexibleDatasetMapper`: rgb mode = detectron2's reader (PNG -> BGR uint8, channels 528 / 570 / 645 nm
   in ImageNet's B / G / R slots), ms mode = rasterio float32 (5 bands in stack order). Augmentation, polygons moved
   with the image (see Training); val = resize to 640 px short side only. Inside the model: (x - PIXEL_MEAN) /
   PIXEL_STD (R2: ImageNet BGR means 103.53 / 116.28 / 123.675, std 1; see Pitfalls for 5 bands).
4. Mask R-CNN scoring (`score_test.py`): `cv2.imread` (BGR uint8) or rasterio -> float32 for D; `DefaultPredictor`
   resizes to 640 px short side, no test-time augmentation; detections >= 0.05 (max 100), masks pasted back at
   1255x922.
5. YOLO: `yolo_export.py` symlinks `frames/A` PNGs and writes polygons normalised to 0-1 (class 0) into
   `yolo_*/A/{images,labels}/{train,val,test}`; Ultralytics reads BGR, converts to RGB (645 nm in the R slot, as COCO),
   / 255, letterbox to 896 px (training: mosaic + augmentation in Training; prediction: 896x672).
6. Onboard (`jetson_bench.py`, `neural_micasense_analyser.py`): steps 1 and 4 per capture with the stored remap tables
   and 8-bit scaling (no ECC). DLS: `jetson_bench.py` uses the stored flight median; `neural_micasense_analyser.py`
   a running median of recent near-level readings (no flight median exists in flight).

## Scripts (in `scripts/`, pipeline order)

| Script | Does |
|---|---|
| `prep_frames.py` | raw captures -> radiance -> undistort + ECC band alignment -> `frames/{A,B,C,D}` |
| `make_band_combos.py` | 3-band options E (camera-like tone mapping) and F (680/570/528) -> `frames/{E,F}` |
| `make_bright_frames.py` | brighter A: G (A x gain) and H (gain + sRGB on the float stack) -> `frames/{G,H}` |
| `make_e5_frames.py` | 5-band E5 (E + 680 / 900 nm in E's rendering) -> `frames/E5/*.tif`, `frames/e5_frames.json` |
| `frames_zeroshot.py` | zero-shot detectree2 on frames (scale test; pseudo-labels at 640 px) |
| `make_label_package.py` / `make_label_images.py` | pick frames for labelling / display-quality label images |
| `train_frames.py` | train on frames; `<model.pth>` fine-tunes, `scratch` trains from random weights |
| `score_test.py` | score a model on the 15 test frames (mask AP/AP50, P/R/F1, count error, ms/frame, bootstrap CIs) |
| `compare_test.py` | side-by-side polygon figures, hand labels vs each scored model (`--clean`: after overlap removal; `--background=<dir>`: draw on `<dir>/<frame>.png` instead of the label-package images; `--run-background=<run>=<dir>`: one run on another background; `--titles=a|b|...`: own panel titles; `--no-title`: no figure title) |
| `overlay_runs.py` | one overlay per test frame and run (hand labels yellow, crowns >= 0.5 magenta) on a chosen background (per run: `<folder>=<score_dir>:<dir>`); cleaned crowns unless `--raw` |
| `five_band_display.py` | viewable PNGs of 5-band frames (D or E5): each band in its own colour, added (display only; also used by `frame_type_figures.py`) |
| `brighten_frames.py` | display-only brightened copies of frames: one linear gain for all channels and frames (99.5th percentile -> 255) |
| `frame_type_figures.py` | for one frame: raw bands stacked unaligned vs frame D, and frame A vs frame E (`init_results/<frame>_*.jpg`) |
| `metrics_table.py` | metrics table (md + csv): input channels / bands, AP50 / AP with CIs, paired AP50 and mask AP vs a reference run (read from the paired file), operating point, matched / false / missed, Jetson detection + pipeline ms + test F1 on the Jetson (`--jetson`, `--jetson-proxy` for an unmeasured row), RTX 4070 ms; `--runner` names the calling script, `--note` adds a paragraph under the table |
| `crown_postprocess.py` | `clean_crowns()`: remove overlapping crowns; as a script, scores the effect on test |
| `paired_test.py` | paired bootstrap of the AP50 difference between two scored runs (`--ap`: mask AP, IoU 0.50-0.95) |
| `tune_threshold.py` | pick the score threshold on validation (after cleaning), score test with it, split the errors |
| `paired_seeds.py` | paired bootstrap between two groups of runs (e.g. three seeds each): difference of the group means |
| `recall_by_shade.py` | recall on dark / middle / bright thirds of the labelled crowns (900 nm relative to the frame's vegetation median) |
| `label_audit.py` | `candidates`: unlabelled crowns found by any of several runs -> contact sheets; `rescore`: add the accepted ones to the labels and rescore every run |
| `labelset_table.py` | accuracy after post-processing (AP on overlap-removed crowns; P / R / F1 at the val threshold) on two label sets, seeds averaged (`init_report/label_audit/postprocessed_R0_R2_R3.md`) |
| `figure_compare_runs.py` | report figure: one test frame, labels (audit additions magenta) + each run's post-processed crowns (green matched / red false / yellow missed) in one row sized for a 7 in text width (`--cols=2`: 2 x 2 grid), PNG + PDF; `all` = one PNG per frame |
| `figure_preprocessing.py` | report figure: one capture through the preprocessing as a row of panels (raw DN, radiometric correction, undistortion + alignment, white balance + white point, sRGB = frame E), computed with `prep_frames.py`'s functions; panels 1-4 on one linear scale shared by the bands (`--display=band`: per-band stretch) |
| `two_branch.py` | R5 backbone (pretrained RGB ResNet + FPN, ResNet-18 branch on 680/900 nm, zero-init merge) |
| `pseudo_labels.py` | teacher pseudo-labels on the unlabelled training frames (cleaned, above a threshold) |
| `distill_r4.py` | R4 stages 1-2: feature distillation with modality dropout, then pseudo-label training |
| `yolo_export.py` / `yolo_train.py` | YOLO-seg dataset from COCO files / train + time a YOLO model |
| `summarise_runs.py` / `time_models.py` | benchmark table over scored runs / back-to-back GPU timing |
| `tidy_predictions.py` | tidy every mask of a scored run (`tidy_mask`) into a new run folder, with shape stats |
| `predict_frames.py` | run a scored Mask R-CNN run on every frame of a flight (no labels): all detections + overlap-removed crowns (`geotransform/r2be_detections/`) |
| `geotransform_track.py` | geotransform every crown of a flight (calibrated camera model) and give IDs across captures; CSV / GeoJSON / overlays / map (`geotransform/geo_tran_crown_and_gps/`; IDs still a draft) |
| `figure_xfeat_matches.py` | figure of XFeat matches between two captures of an online_mapper run (frame E, E3, the run's quarter turns, RANSAC inliers blue / rejected orange, crown outlines) |
| `geotransform_maps.py` | from a `geotransform_track.py` folder: `map_all_footprints.png` (all capture footprints + tree IDs) and `map_flight_path.png` (GPS flight path with direction arrows + tree IDs) |
| `sift_registration_test.py` / `sift_common.py` | SIFT, ORB or XFeat registration of capture pairs on several inputs (E, E570, E3, D900, D5, F900, F5; `ORB-<input>`, XFeat `XF-` / `XFS-` (semi-dense) / `XFLG-<input>` (LighterGlue)) with GPS / forward-backward checks (`geotransform/sift_test/`, `geotransform/feature_test_E_orb/`, `geotransform/geo_tran_xfeat_E/registration_test/`) / shared geometry, features (E3, ORB and XFeat count coincident pooled matches once; XFeat turns capture b to a's heading by quarter turns) and `register()` |
| `feature_gate_test.py` | per-crown evidence test of a matcher: matches near the GPS prediction and crowns with >= 3 agreeing matches, consecutive and cross-line (also at each pair's best offset), each against re-paired matches (chance); feature / matching timing, `--device=cpu`, `--timing-only=N` (`geotransform/geo_tran_xfeat_E/gate_test/`) |
| `geotransform_sift.py` | crown IDs from SIFT or ORB registration (`--input=<kind>`, + GPS-prior crown fallback), per-capture least-squares position adjustment (`geotransform/geo_tran_{sift,orb}_<input>/`); `--range=FIRST-LAST` keeps only those capture numbers |
| `geotransform_videos.py` | from a crown-ID folder: `videos/overlays.mp4` (overlays in capture order), `videos/map.mp4` (2D map filling up per capture: trees at their final position, coloured by captures seen so far, dotted footprint of the current capture, its IDs labelled; final map held 2 s) and `videos/side_by_side.mp4`; `--rate` captures/s (default 1), `--fps` (10), `--hold` (2 s), `--only=<videos>`, `--suffix=<s>` |
| `compare_geo_runs.py` | label-free comparison of crown-ID folders: quantity (IDs, consecutive linking, cross-line same-ID overlap, duplicates), quality (links refused, spread, outlier sightings, distance between a tree's pass means) and errors (wrong merges cross-line / within-line, split IDs = another ID < 1.5 m, IDs after merging IDs < 2 m apart) (`geotransform/comparison.md`) |
| `make_online_mapper.py` | fill `online_mapper/data/flight_<F>/` (raw captures, tables, camera, reference per flight; model shared) and write `online_mapper.tar.gz` (code + 0012SET) and `online_mapper_flights_0010_0011.tar.gz` (the online tree mapper prototype; its code is the `online_mapper/treemap/` package) |
| `mosaic_crowns.py` | Pix4D mosaic rendered like frame E (`--match-frames` brightness, `--render-only`), R2b crowns over tiles -> `mosaic/r2be_crowns*/` |
| `compare_mosaic.py` | an online-mapper run vs the Pix4D mosaic: our mosaics (fitted vs GPS poses, sharpness), tree outlines overlaid, tree-level matching vs mosaic crowns (`--crowns=`) |
| `register_to_mosaic.py` | XFeat registration of each capture to the E-rendered mosaic -> reference poses; position / heading / scale errors of the fitted and GPS poses |
| `figure_map_on_mosaic.py` | 2 x 2 figure of a run on the Pix4D mosaic: final map (one similarity for the flight) and interior crown sightings placed with their mosaic-registered poses (overview + zoom, sightings coloured by tree ID), overlap with the mosaic's crowns vs a random-shift chance level (`map_on_mosaic.{png,json}`) |
| `figure_patch_ortho_map.py` | an online-mapper run next to an OpenDroneMap orthomosaic of the same captures: map aligned onto the orthomosaic by one similarity (5 pixels per capture projected by both camera models), orthomosaic masked to ODM's image footprints; `ortho.png`, `ortho_grid.png`, `map.png`, `overlay.png`, `map_vs_ortho.png` (same extent, 5 m grid), `counts.md`, `alignment.json` |
| `fit_external_flight.py` | calibrate another MicaSense camera's flight for one online_mapper run: altitude gate, lens + ECC band alignment -> maps.npz, frame-E constants (`--e-mode=bare|match:<flight>`, `--roles`), heading offset + scale from XFeat registrations vs GPS (`--lags`, `--scale-from=grid|ratio`) |
| `external_input_test.py` | R2b crowns per frame for frame-E variants (blue-slot band x bare / match) of a `fit_external_flight.py` calibration |
| `make_jetson_bundle.py` / `jetson_bench.py` | build `jetson_bench/` (+ `.tar.gz`) / time the onboard pipeline per stage |
| `make_jetson_bench_init.py` / `jetson_bench_init.py` / `bench_table.py` | build a Jetson bundle for any scored runs (`jetson_bench_init/`: R0 on E, R2b E, R4 on D; `jetson_bench_e/`: R0-E, R1-E, R2-E, R4-E5; reads each score folder) / time one model, input A, E, D or E5, with memory (PyTorch peak, system RAM sampled every 0.1 s) / table of the results (accuracy, runtime, spare in 1 s, RAM, power / GPU load / temperature from per-run tegrastats logs) |
| `mosaic_zeroshot.py`, `quicklook.py` | Pix4D orthomosaic baseline and quick-look figures |

Runner scripts with the exact commands: `train_manual/run_R1.sh`, `train_manual/run_R2_R3.sh`,
`train_manual/run_R4_R5_Y.sh` (R5, R4, Y1, Y2), `train_manual/run_R2b.sh` (R2b on G / E / H + R2 rerun; given
`<opt>:<train dir>:<run label>` arguments it runs only those), `eval_3bands/run_3bands.sh` (E / F scoring),
`init_results/make_init_results.sh` (overlays and comparisons of R0, R2b E, R3 on E5), `init_results/make_metrics_table.sh` (metrics table of R0 on E, R2b E, R3 on E5 +
paired tests vs R2b E), `train_manual/run_init_E.sh` (initial-results report, 2026-11-12: R1 on E and A, R4 on E5,
then paired tests, tables and the `jetson_bench_e/` bundle; its follow-up `run_init_E_s2.sh` trains the R2-E second seed;
`run_seeds3.sh` the third R2 seeds on E and A; `run_R3_E5.sh` R3 on E5, three seeds; `init_E_tables.sh` redoes the paired tests, shade recall and tables for R0-R3, with the Jetson results from `jetson_bench_e_results_orin/`). No runner records R0's
scoring, the val scoring of R0-R3, or the comparison steps (`crown_postprocess.py`, `tune_threshold.py`,
`paired_test.py`, `time_models.py`, `summarise_runs.py`, `compare_test.py`, `tidy_predictions.py`); their commands
follow each script's Usage line. `train_frames.py`, `score_test.py`, `pseudo_labels.py` and `time_models.py` know options
A-H and E5; any `.tif` option is 5-band (`imgmode="ms"`, float32 input); `distill_r4.py --opt=E5` distils into an E5
student. `yolo_export.py` knows only A-D.

## Training

**Starting weights.** detectree2 `models/250312_flexi.pth` (R0 as is; start of R2-R5): ImageNet ResNet-101 -> COCO
Mask R-CNN R-101 FPN 3x -> RGB tree crowns at Harapan, Danum, Paracou, Sepilok (tropical) and Cambridge (urban), ~100 m
tiles. detectree2's own two-stage training: `backbone_freeze` 2 (stem + res2 frozen) until convergence, then 0 (all
layers) for 200 steps; SGD LR 0.001, momentum 0.9, weight decay 0.001, 120 warm-up iterations
(`../detectree2/model_garden/README.md`).

**Mask R-CNN recipe** (`train_frames.py`, all of R1-R5; one stage, nothing frozen): short side 640 px for train / val /
test (~4.7 cm/px); augmentation rotation 0-360 deg, horizontal + vertical flips, short side 544-736 px, random 512 px
crop, brightness x0.7-1.5, contrast x0.6-1.3 (no hue / saturation jitter: channels are wavelengths). SGD momentum 0.9,
LR 3.389e-4, 2 images per batch, weight decay 1e-3, 120 warm-up iterations, max 8000 iterations with LR x0.1 at 70% and
90%; ROI heads sample 512 regions per image (25% positive), RPN 1024 anchors. Validation mask AP50 every 400
iterations, early stopping after 8 evaluations without improvement; `model_N.pth` = checkpoint at the N-th evaluation:
R1 `D_scratch/model_9` (3600 it), R2 `A_finetune/model_3` (1200), R3 `D_finetune/model_5` (2000), R4
`D_distill/model_7` (2800, stage 3), R5 `D_twobranch/model_1` (400). R1 (scratch): R-50 GN config, LR 0.0025, weight
decay 1e-4, per-band pixel mean / std. Validation AP50 peaks early for every fine-tuned run; runs take 12-25 minutes.

**YOLO** (`yolo_train.py`, Ultralytics 8.4, from COCO `yolo11n-seg.pt`; YOLO picks `best.pt` on val): 896 px long side,
batch 8, AMP; `optimizer=auto` chose AdamW LR 0.002 (< 10k iterations). Default augmentation: mosaic (off for the last
10 epochs), HSV (h 0.015, s 0.7, v 0.4), translate 0.1, scale 0.5, left-right flip; no rotation or vertical flip. Y1:
16 hand-labelled frames, 600 epochs (2 iterations each), best epoch 493. Y2: stage A on `yolo_y2/A` (142 frames)
stopped at epoch 121 of 150; stage B on the hand labels, best at epoch 5 of 155 (so Y2 is mostly the pseudo-label model).

**Losses.** Mask R-CNN: RPN objectness BCE + RPN box L1 + ROI class cross-entropy + ROI box L1 + per-pixel BCE on the
28x28 mask of positive regions. YOLO11-seg: 7.5 CIoU + 1.5 DFL (box edges as distributions over 16 bins) + 0.5 BCE
class + 7.5 mask BCE (32 prototypes x coefficients at 1/4 resolution, inside the GT box, divided by box area), positives
from a task-aligned assigner; `sem_loss` is always 0 for YOLO11. R4 adds MSE between student and R2 FPN features.

## Results (15 hand-labelled test frames, 261 crowns; benchmark complete 2026-11-06)

Same ground resolution for every run (Mask R-CNN: 640 px short side; YOLO: 896 px long side). Test F1 uses overlap
removal and the score threshold chosen on the 11 validation frames (`tune_threshold.py`); mask AP50 / AP rank every
detection. Each run has three F1 values: `summary.json` (raw, score >= 0.5; R2 0.751), `postprocess.json` (cleaned,
>= 0.5; R2 0.784) and `threshold.json` (cleaned, val-chosen threshold; R2 0.843 = the "Test F1" below). Table:
`summarise_runs.py` -> `eval_test/benchmark_table.md`. ms/frame = range of the median over two back-to-back
`time_models.py` passes (`eval_test/timing_rtx4070*.json`) on the shared RTX 4070, frame in memory -> full-resolution
masks; one pass can be off by ~50% (another user's job was on the GPU).

| Run | What | Model (params) | Input | Test mask AP50 (95% CI) | Mask AP | Threshold | Test P / R | Test F1 | ms/frame | GPU MB |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 | pretrained, no training | Mask R-CNN R-101 (63M) | pseudo-RGB | 0.665 (0.574-0.748) | 0.306 | 0.45 | 0.625 / 0.651 | 0.638 | 85-127 | 1790 |
| R1 | random weights, hand labels | Mask R-CNN R-50 GN (45M) | 5 bands | 0.787 (0.710-0.864) | 0.349 | 0.65 | 0.791 / 0.782 | 0.786 | 82 | 1730 |
| **R2** | **pretrained, fine-tuned** | Mask R-CNN R-101 (63M) | pseudo-RGB | **0.869** (0.798-0.934) | **0.462** | 0.90 | 0.886 / 0.805 | **0.843** | 78-79 | 1790 |
| R3 | as R2, + 680/900 nm inputs | Mask R-CNN R-101 (63M) | 5 bands | 0.871 (0.806-0.932) | 0.452 | 0.85 | 0.808 / 0.839 | 0.823 | 68-100 | 1790 |
| R4 | distilled from R2 (3 stages) | Mask R-CNN R-101 (63M) | 5 bands | 0.840 (0.755-0.921) | 0.463 | 0.90 | 0.896 / 0.793 | 0.841 | 64-88 | 1590 |
| R5 | two branches (+ R-18 on 680/900) | Mask R-CNN R-101 + R-18 (77M) | 5 bands | 0.864 (0.803-0.920) | 0.452 | 0.80 | 0.842 / 0.835 | 0.838 | 81-133 | 1850 |
| Y1 | YOLO, hand labels | YOLO11n-seg (2.9M) | pseudo-RGB | 0.787 (0.700-0.868) | 0.348 | 0.45 | 0.726 / 0.801 | 0.761 | 18-19 | 300 |
| Y2 | YOLO, R2 pseudo-labels + hand labels | YOLO11n-seg (2.9M) | pseudo-RGB | 0.813 (0.753-0.871) | 0.436 | 0.35 | 0.729 / 0.816 | 0.770 | 18-19 | 250 |

Paired bootstrap on mask AP50 (`paired_test.py`, same resampled frames for both runs):

| Comparison | Isolates | AP50 difference (95% CI) | Ahead in |
|---|---|---|---|
| R2 - R0 | fine-tuning on hand labels (pseudo-RGB) | +0.204 (+0.134 to +0.276) | 100% |
| R3 - R1 | pretrained start vs random weights (5 bands) | +0.085 (+0.044 to +0.122) | 100% |
| R3 - R2 | adding 680 + 900 nm as extra inputs | +0.002 (-0.020 to +0.026) | 59% |
| R4 - R2 | distillation into a 5-band student | -0.030 (-0.053 to -0.005) | 1% |
| R5 - R2 | two-branch 5-band network | -0.006 (-0.036 to +0.025) | 37% |
| Y2 - Y1 | R2 pseudo-labels for YOLO | +0.026 (-0.027 to +0.082) | 81% |
| Y1 - R2 | YOLO vs Mask R-CNN, hand labels only | -0.082 (-0.131 to -0.032) | 0% |
| Y2 - R2 | YOLO with pseudo-labels vs Mask R-CNN | -0.056 (-0.087 to -0.026) | 0% |

- Fine-tuning the pretrained detectree2 model on ~240 hand-labelled crowns is the big gain; pretrained weights beat
  training from scratch. R0 misses 91 crowns, R2 51.
- **None of three ways of adding 680 / 900 nm helps crown delineation**: extra inputs (R3), distillation (R4, slightly
  worse) and two branches (R5). Segment crowns from pseudo-RGB and compute NDVI / PRI from all five bands inside them.
  Why: see "Why 680 / 900 nm do not help".
- R4: stage-1 feature loss fell from 5.2 to 0.38 (with bands 1-3 blanked the student roughly reproduces the teacher's
  features from 680/900 nm), but after stage 3 it is no better than its teacher R2.
- R5: best checkpoint was its first evaluation (iteration 400), before the new branch had trained; validation AP50
  then fell from 85% to 77-82%, so R5's score is essentially its RGB branch.
- YOLO11n-seg: 22x fewer parameters, ~4-7x faster and ~7x less GPU memory than Mask R-CNN, but 0.06-0.08 AP50 lower and
  test F1 0.76-0.77 vs 0.84. R2's pseudo-labels mainly improve YOLO's outlines (mask AP 0.348 -> 0.436). YOLO tends to
  split one crown into fragments (Y1) and to miss crowns in dense canopy (Y2). Its confidences are calibrated
  differently (thresholds 0.35-0.45 vs 0.80-0.90).
- Compute per frame: R2 169.5 G multiply-adds at 640x871 (fvcore: backbone + FPN 119, RPN 28, ROI heads 22);
  YOLO11n-seg 14.5 GFLOPs as Ultralytics counts (2 per multiply-add, so ~7.3 G) at 896x672: ~23x less. Weights files:
  R2 252 MB (weights only), YOLO `best.pt` 6.1 MB. YOLO's desktop speed-up (4-7x) is smaller than its compute saving.
- Jetson decision: fly R2 if it fits the frame interval on the Orin Nano (1 s; 2-3 s if processing every 2nd or 3rd
  frame, which still covers the ground at ~80% overlap); otherwise Y2 exported to TensorRT. **Measured 2026-11-09: R2
  fits** (~0.46-0.52 s per capture at 15 W, every frame), so no YOLO / TensorRT is needed; see "Onboard timing".
- Outputs per run: `eval_test/<run>/` (summary.json, per_frame.csv, overlays/, postprocess.json, threshold.json);
  validation scores in `eval_val/<run>/`. Side-by-side figures (`compare_test.py`) for every test frame, each with
  `overview.jpg` (frames where the models differ most): `eval_test/compare/` (raw, R0-R3), `eval_test/compare_clean/`
  (cleaned, R0-R3), `eval_test/compare_clean_R2_R5_Y/` (cleaned, R2, R4, R5, Y1, Y2) and `eval_test/compare_yolo_tidy/`
  (Y1, Y2 and their tidied runs, **raw**: the tidy runs have no `predictions_clean.json`). All of these, and
  `eval_test/<run>/overlays/`, are drawn on the brightened label-package images.
- `init_results/` overlays (`init_results/make_init_results.sh`; built 2026-11-11, R3 replaced R4 on 2026-11-13 at the
  user's request): R0, R2b E and R3 on E5 on the 15 test frames. Crowns come after overlap removal at score >= 0.5,
  each model as run on its own input; nothing re-run.
  - `r0`: R0 run on frame E (`eval_3bands/test/R0_zeroshot_E`, 318 crowns).
  - `r2`: R2b E, the current model, trained and tested on E (`eval_test/R2b_finetune_E`, 329 crowns). Panels in the
    comparison figures are titled "R2b".
  - `r3`: R3 on E5, seed 1 (`eval_test/R3_finetune_E5`, 322 crowns; the latest R3, as in the `init_report` table).
  - `results_orig/`: each model drawn on the frame it read. Hand labels, r0 and r2 are on `frames/E`; r3 is on frame
    E5, shown as the five-band colour composite (`five_band_display.py ... E5` -> `init_results/background_E5/`,
    display only).
  - `results_e/`: the same crowns, all on `frames/E` (E5's first three bands are E).
  - Each has `r0/ r2/ r3/` (`overlay_runs.py`, `r3=<run>:<background dir>`; hand labels yellow, crowns magenta) and
    `comparison/` (`compare_test.py --clean --background=frames/E --run-background=R3_finetune_E5=<dir>`; green
    matched, red false, yellow missed).
  - `overview.jpg` (both folders) shows frames 0007, 0013, 0040 and 0019, where the models' F1 differs most.
  - Before 2026-11-13 the third model was R4 on D (`eval_test/R4_distill_D`, 301 crowns, drawn on the D composite in
    `results_orig/`). Its overlays and `background_D/` were deleted; the runner header records it.
  - Replaced `original_A/` and `brightened_A/` (R0, R1, R2, R5 on frames/A and on frames/A x 4.11), which were deleted.
    The x 4.11 test frames were kept as `eval_bright/frames_test/` (the `eval_bright` input).
  - E looks greyer than A: vegetation B/R 1.45 and G/R 1.36 vs 2.0 / 1.9 in A (frame 0098). This comes from E's missing
    black offset and sRGB gamma, which lift the dim red, not from its white balance (band gains relative to 570 nm
    9.73 / 1 / 1.56 vs A's stretch 9.87 / 1 / 1.53).
- `init_results/metrics_table.{md,csv}` (`make_metrics_table.sh`): the overlay models R0 on E, R2b E and R3 on E5
  (seed 1), with paired tests vs R2b E (`paired_vs_R2b.txt`, AP50 and mask AP).
  - E5 is the 5-band input: frame E plus 680 / 900 nm in E's rendering.
  - History: replaced the R0 / R1 / R2 / R5 table and `paired_vs_R2.txt` (2026-11-11). On 2026-11-13 the third row
    went R4 on D -> R4 on E5 -> R3 on E5, at the user's request, to match the overlays.

  | Run | Test AP50 | Mask AP | AP50 / mask AP vs R2b (95% CI) | Threshold | P / R / F1 | Matched / false / missed | Jetson detection / pipeline ms (300 / 1000) | Jetson F1 (agreement) | RTX 4070 ms |
  |---|---|---|---|---|---|---|---|---|---|
  | R0 on E | 0.750 | 0.403 | -0.135 (-0.181 to -0.095) / -0.108 (-0.151 to -0.070) | 0.45 | 0.592 / 0.774 / 0.671 | 202 / 139 / 59 | 367 / 435, 493 / 564 | 0.673 / 0.675 (0.997) | 98 |
  | R2b E | **0.885** | **0.511** | reference | 0.75 | 0.815 / 0.862 / **0.838** | 225 / 51 / 36 | 354 / 420, 477 / 544 | 0.840 / 0.838 (1.000) | 97-98 |
  | R3 on E5 | 0.850 | 0.480 | -0.034 (-0.061 to -0.007) / -0.031 (-0.051 to -0.011) | 0.75 | 0.780 / 0.843 / 0.810 | 220 / 62 / 41 | not measured; R4 on E5: 372 / 429, 526 / 590 | not measured | 74 |

  - **R3 seed 1 vs R2b seed 1** is significant, but it compares R3's weakest seed (AP50 0.850 / 0.895 / 0.878) with
    R2's best (0.885 / 0.867 / 0.883). Over three seeds each they are equal (`init_report/seeds_R3_vs_R2.txt`):
    AP50 -0.004 (-0.011 to +0.005), mask AP +0.005.
  - The table carries this as a note (`metrics_table.py --note=...`).
  - **Jetson:** R0 and R2b measured in the jetson_bench_e run (`jetson_bench_e_results_orin/results_orin/`, 15 W,
    2026-11-12).
    - R3 was never run on the Jetson. Its cells cite R4 on E5 (same network, the same E5 input, only other weights)
      via `--jetson-proxy=R3_finetune_E5:eval_test/R4_distill_E5`; the CSV marks it in `jetson_source`.
    - The Jetson columns are detection ms, pipeline ms per capture, and test F1 on the Jetson with its agreement with
      the desktop's crowns.
  - Earlier third rows, for reference:
    - R4 on D: 0.840 / 0.463, F1 0.841, never run on the Jetson.
    - R4 on E5: 0.868 / 0.469, F1 0.810, measured on the Jetson.
  - **RTX 4070 ms:** two back-to-back passes on the idle GPU, redone on 2026-11-13 with R3
    (`eval_test/timing_rtx4070_init{,_pass2}.json`; `--time` redoes them).
    - The timing includes pasting a full-resolution mask for every detection >= 0.05, so it follows the detection
      count per frame. That is why the 5-band model is fastest here.
    - R2b E (97-101 ms) is not comparable with R2's 78-79 ms from 2026-11-06 (other session, other GPU load).
  - Bold marks the best value per column (AP50, mask AP, F1), not a whole row.
- Frame-type figures for test frame 0012SET_IMG_0137 (2026-11-11, `frame_type_figures.py 0012SET_IMG_0137
  init_results`; two full frames side by side, no zoom):
  - `init_results/0012SET_IMG_0137_raw_bands_vs_D.jpg`: the five raw TIFFs stacked without alignment next to frame D.
    - No title, legend or caption; only the labels "Raw Bands, Unaligned" and "Preprocessed Five-Band Input".
    - Each band has its own colour (hues 72 deg apart, so equal values add up to grey).
    - Both panels use the same per-band 0.5-99.5% display stretch, so only the geometry differs.
    - In raw, the other bands sit 17-30 px from 900 nm, which shows as coloured ghosts. Measured from
      `jetson_bench/maps.npz` at the frame centre (x / y): 528 +0 / -26, 570 +5 / -21, 645 +23 / -17, 680 +13 / -25.
  - `init_results/0012SET_IMG_0137_A_vs_E.jpg`: frames/A next to frames/E as stored; only the labels "Original
    Three-Band Input" and "Brightened Three-Band Input". Frame mean
    R / G / B is 12 / 22 / 24 in A and 68 / 90 / 97 in E.

Overlap removal (`crown_postprocess.py`: mask IoU > 0.3 or > 60% inside a better crown -> dropped; contested pixels
to the higher score; crowns left with < 50% of their area or < 1600 px dropped). Settings not tuned (tune on val).

| Run | Version | Crowns at 0.5 (261 true) | Precision | Recall | F1 | Mask AP50 | Double-counted crown pixels |
|---|---|---|---|---|---|---|---|
| R0 | raw / cleaned | 260 / 244 | 0.635 / 0.660 | 0.632 / 0.617 | 0.633 / 0.638 | 0.665 / 0.623 | 4.9% / 0% |
| R1 | raw / cleaned | 331 / 282 | 0.634 / 0.734 | 0.805 / 0.793 | 0.709 / 0.762 | 0.787 / 0.762 | 19.6% / 0% |
| R2 | raw / cleaned | 349 / 323 | 0.656 / 0.709 | 0.877 / 0.877 | 0.751 / **0.784** | 0.869 / 0.861 | 4.7% / 0% |
| R3 | raw / cleaned | 381 / 342 | 0.619 / 0.690 | 0.904 / 0.904 | 0.735 / **0.783** | 0.871 / 0.866 | 8.6% / 0% |
| R4 | raw / cleaned | 316 / 301 | 0.709 / 0.731 | 0.858 / 0.843 | 0.776 / 0.783 | 0.840 / 0.830 | 2.8% / 0% |
| R5 | raw / cleaned | 383 / 327 | 0.601 / 0.697 | 0.881 / 0.874 | 0.714 / 0.776 | 0.864 / 0.861 | 9.9% / 0% |
| Y1 | raw / cleaned | 289 / 271 | 0.702 / 0.738 | 0.778 / 0.766 | 0.738 / 0.752 | 0.787 / 0.772 | 7.5% / 0% |
| Y2 | raw / cleaned | 269 / 261 | 0.762 / 0.774 | 0.785 / 0.774 | 0.774 / 0.774 | 0.813 / 0.792 | 3.1% / 0% |

Cleaning helps the fixed-threshold output used for per-crown indices (precision, F1, no double counting); mask AP
drops slightly because it ranks every detection, including the low-score ones cleaning removes. YOLO also produces
overlapping masks (3-8% of pixels), so the cleaning applies to it too.

**Current model: R2b** (since 2026-11-11, the user's choice): `train_manual/E_finetune/model_1.pth` + its
`config.yaml`, input E (`frames/E`), overlap removal, threshold 0.75; test AP50 0.885, mask AP 0.511, P / R / F1 0.815 /
0.862 / 0.838 (seed 1; the best of six R2 runs, but three seeds per input show E and A equal for a fine-tuned model:
see "Initial-results report"). Previous best, still the onboard
model: **R2** (`train_manual/A_finetune/model_3.pth`, pseudo-RGB A, threshold 0.90; R4 reaches the same test F1 with a
5-band input but adds nothing).

**Where R2 on E is tested and saved (index, checked 2026-11-20).** Three seeds, all tested on the 15 test frames of
flight 0012SET read as `frames/E/*.png`; the 11 validation frames (also E) choose each threshold.

| Seed / run | Trained | Results folder | Test AP50 / mask AP | Threshold | F1 on 261 / 282 labels |
|---|---|---|---|---|---|
| 1, `R2b_finetune_E` (current model) | 2026-11-11 | `eval_test/R2b_finetune_E/` | 0.885 / 0.511 | 0.75 | 0.838 / 0.857 |
| 2, `R2b2_finetune_E` | 2026-11-12 | `eval_test/R2b2_finetune_E/` | 0.867 / 0.463 | 0.85 | 0.826 / 0.841 |
| 3, `R2b3_finetune_E` | 2026-11-12 | `eval_test/R2b3_finetune_E/` | 0.883 / 0.496 | 0.85 | 0.837 / 0.849 |

- Test folders hold `summary.json`, `threshold.json`, the predictions, `per_frame.csv` and overlays; validation scores
  are in `eval_val/<run>/`.
- **Latest results (2026-11-13), on the audited labels (282 crowns):** `init_report/label_audit/`.
  - Mean of the three seeds: AP50 0.876, mask AP 0.489, P / R / F1 0.872 / 0.827 / 0.849, 34 false crowns
    (`postprocessed_R0_R2_R3.md`).
  - Per seed: `rescore.md`. Thresholds: `threshold_sweep_audited.txt`.
- **Elsewhere:** Jetson (seed 1, 2026-11-12) in `jetson_bench_e_results_orin/results_orin/r2_*.json`.
  - Figures on the audited labels: `init_report/figures/` (named "R1" there).
  - Figures on the original labels: `init_report/comparison_images/` and `init_results/results_{orig,e}/`.

The error analysis below is R2's (on A):
At that point R2 makes 27 false crowns (14 at the frame edge) and misses 51. The 27 interior crowns it misses entirely
are small and shaded: median 17 m2 vs 51 m2 for found crowns; 48% darker in NIR than the frame median vs 11% of found
crowns. Val F1 is flat between thresholds 0.80 and 0.90 (0.83), so the choice is not fragile.

### Why 680 / 900 nm do not help (analysis 2026-11-09, test frames; one-off scripts, not kept)

| Model | First-layer filter norm, RGB bands | 680 / 900 nm | Test AP50, all bands | 680 + 900 blanked | 528-645 blanked |
|---|---|---|---|---|---|
| R1 (random weights) | 0.19-0.20 | 0.21 / 0.21 | 0.787 | 0.812 | 0.507 |
| R3 (extra inputs) | 0.46-0.74 | 0.006 / 0.011 | 0.871 | 0.855 | 0 (no detections >= 0.05) |
| R4 (distilled) | 0.46-0.73 | 0.038 / 0.032 | 0.840 | 0.854 | 0.392 |
| R5 (two branches) | 0.46-0.74 | merge norms 0.008-0.14 | 0.864 | 0.864 | 0 |

Filter norm = mean L2 norm of the 7x7 first-layer filters for that input band (R5: its zero-init 1x1 NIR -> FPN merge,
256x256 per level). Blanked = band replaced by its per-frame mean, then `score_test.py`.
- The pretrained 5-band models run on RGB: their 680 / 900 nm weights start at zero and stay at 1-8% of the RGB
  weights; blanking those bands changes AP50 by noise only, blanking RGB destroys them. R1, which uses all bands
  equally, scores higher without them (overfitting with 16 frames). R4 copies R2's features (so at best equals R2) and
  inherits its pseudo-label errors. R5's merge never opened before early stopping, and later checkpoints overfit.
- Little extra information for delineation: inside crowns a linear fit on 528 / 570 / 645 nm explains 88% of 680 nm and
  77% of 900 nm variance; crown-edge contrast (Cohen's d, 7 px rings inside vs outside each hand polygon) is 0.10-0.13
  in every band (gaps are shadow, dark in all bands). The rest of 900 nm is mostly sunlit vs shaded foliage within a
  crown.
- Same hard cases: R2-R5 all miss the same 31 test crowns (66 missed by at least one): small (median 18 m2 vs 51 m2
  found), normal NDVI (0.64 vs 0.62). A shape / size problem in closed canopy, not a spectral one.
- The test set cannot measure where NIR should help (dead / stressed crowns): only 7 crowns have NDVI < 0.5 (0.36-0.49,
  test image ids 9, 12, 13; none dead). Missed: R2 5, R3 3, R4 7, R5 5, R1 7, Y2 5, R0 6; low-NDVI crowns are missed
  more (R2 71% vs 20% overall), but 7 crowns cannot separate the models. Paired tests on 15 frames resolve only about
  +-0.02-0.03 AP50.
- Input encoding (secondary): red and 680 nm get only ~31 and ~22 8-bit levels on a test frame, and R3 / R4 normalise
  680 / 900 nm with ImageNet's B / G means (103.5, 116.3) and std 1, while the training frames' means are ~60 / ~124
  (std ~77 / ~51); R1 and R5 use the data's mean / std.

### Other 3-band inputs E and F (2026-11-09; models as trained on A, no retraining)

`eval_3bands/run_3bands.sh` (tmux `-L aer1515`, session `bands3`) scores R0, R2, Y1, Y2 on E and F:
`eval_3bands/{test,val}/<run>_{E,F}/` (as `eval_test/`, `eval_val/`), thresholds from val (`tune_threshold.log`),
overlap removal (`crown_postprocess.log`), paired AP50 vs the same model on A (`paired_test.txt`), table
`benchmark_table.md` (its ms/frame is a single pass on the shared GPU: ignore), figures `compare_clean_R0_R2/`,
`compare_clean_Y1_Y2/`. 5-band models (R1, R3-R5) cannot read a 3-band image.

| Model | Input | Test mask AP50 | Mask AP | Threshold | Test P / R | Test F1 | Paired AP50 vs A |
|---|---|---|---|---|---|---|---|
| R0 | A / E / F | 0.665 / **0.750** / 0.667 | 0.306 / **0.403** / 0.301 | 0.45 / 0.45 / 0.35 | E 0.592 / 0.774 | 0.638 / **0.671** / 0.631 | E **+0.085 (+0.042 to +0.133), 100%**; F +0.002 (-0.017 to +0.023), 53% |
| R2 | A / E / F | 0.869 / 0.871 / 0.868 | 0.462 / 0.484 / 0.459 | 0.90 / 0.75 / 0.85 | E 0.733 / 0.885 | **0.843** / 0.802 / 0.829 | E +0.001 (-0.028 to +0.037), 55%; F -0.001 (-0.010 to +0.014), 49% |
| Y1 | A / E / F | 0.787 / 0.729 / 0.807 | 0.348 / 0.351 / 0.359 | 0.45 / 0.35 / 0.40 | E 0.845 / 0.648 | 0.761 / 0.733 / 0.761 | E **-0.058 (-0.105 to -0.010), 1%**; F +0.020 (+0.009 to +0.028), 100% |
| Y2 | A / E / F | 0.813 / 0.811 / 0.824 | 0.436 / 0.445 / 0.447 | 0.35 / 0.30 / 0.40 | F 0.765 / 0.812 | 0.770 / 0.776 / 0.788 | E -0.002 (-0.034 to +0.030), 42%; F +0.010 (+0.001 to +0.019), 99% |

- E helps the model that never saw our frames: R0 +0.085 AP50, mask AP 0.306 -> 0.403, so detectree2's pretrained
  model prefers natural-looking brightness over A's dark per-band stretch (part of R0's domain gap).
- For models trained on A, E is a domain shift: R2 keeps AP50 (mask AP +0.02) but over-detects (402 raw crowns at 0.5
  vs 349 on A; F1 0.843 -> 0.802 even with its own threshold); Y1 loses recall (0.801 -> 0.648); Y2 unchanged.
- F (680 nm red) changes almost nothing for Mask R-CNN; a small, consistent AP50 gain for YOLO (+0.01 to +0.02). Y1 on
  F has the same test P / R / F1 as on A by coincidence (288 crowns, 209 matched, at 0.40 vs 0.45).

### Brighter network input (2026-11-10; existing models, no retraining)

`frames/A` is radiance -> reflectance-like (flight-median DLS) -> undistorted + aligned -> one global per-band 8-bit
stretch over all flights, whose top is set by bright bare ground, so canopy frames are dark. Inputs compared on the
labelled frames (channels B / G / R = 528 / 570 / 645 nm; "after -mean" is what R2 sees: ImageNet means subtracted, std
1; ImageNet itself is ~0 +- 57):

| Input | Frame mean B, train / test | Distinct 8-bit levels in test crowns (B / G / R) | Clipped: train frames / test crowns | Test after -mean: mean / std |
|---|---|---|---|---|
| A (training input) | 71 / 23 | 84 / 89 / 60 | 1.1% / 0% | -81 to -112 / 8-14 |
| A x 4.113 (`brightened_A`: test frames' 99.5th percentile -> 255) | 153 / 93 | 62 / 62 / 58 (no new levels; top merged by clipping) | 30.9% / 1.7% | -11 to -76 / 31-55 |
| E (float stack, bare-ground white balance, sRGB) | 135 / 95 | 118 / 131 / 114 | 1.1% / 0% | -9 to -58 / 16-21 |

| Model | Input A / E / A x 4.113 | Test mask AP50 | Mask AP | Paired vs A | Val-chosen threshold, test P / R / F1 |
|---|---|---|---|---|---|
| R0 | | 0.665 / 0.750 / **0.784** | 0.306 / 0.403 / **0.423** | brightened: AP50 **+0.118** (+0.055 to +0.183), mask AP **+0.117** (+0.077 to +0.159); brightened - E: AP50 +0.034 (-0.001 to +0.072), 97% | - |
| R2 | | 0.869 / 0.871 / 0.868 | 0.462 / 0.484 / **0.510** | brightened: AP50 -0.001 (-0.032 to +0.038); mask AP **+0.047** (+0.018 to +0.079), 100%; IoU 0.5 / 0.7 / 0.9: -0.001 / +0.079 / +0.004 | A 0.90: 0.886 / 0.805 / **0.843**; brightened 0.80: 0.795 / 0.831 / 0.813 (false crowns at the frame edge 43 vs 14) |

- The pretrained backbone wants brightness more than natural colour: brightened A (A's colours) beats E for R0.
- R2 outlines crowns better on brightened input (mask AP, IoU 0.7) but its scores are tuned to A: more false crowns at
  the frame edge, lower F1. So brighten the input only together with retraining (R2b), not as an onboard tweak to R2.
- Brightening the 8-bit frames adds no detail and clips 31% of training-frame pixels (bare ground); a gain (or gain +
  gamma) applied to the float stack before rounding keeps more levels. Any fixed transform can be reproduced onboard
  (`neural_micasense_analyser.py` takes the network input from the bundle's `meta.json`).
- Caveat: the 4.113 gain was set from the test frames' brightness (no labels used). Runs:
  `eval_bright/test/{R0_zeroshot_Abright,R2_finetune_Abright}`, `eval_bright/val/R2_finetune_Abright`, brightened val
  frames `eval_bright/frames_val/`; test frames `eval_bright/frames_test/` (made by `brighten_frames.py`, gain in
  its `brighten.json`; the runs read them through a temporary symlinked `A` folder, so their `summary.json` says
  option A).

**R2b: R2's recipe retrained on brighter input (2026-11-11, `train_manual/run_R2b.sh`).** One run per input, plus R2
retrained on A with a new random seed (R2r) to show run-to-run noise. Paired tests vs R2 (`train_manual/R2b_paired.txt`):

| Run | Input | Best checkpoint (val AP50) | Test AP50 | Mask AP | AP50 vs R2 | Mask AP vs R2 | Threshold | Test P / R / F1 |
|---|---|---|---|---|---|---|---|---|
| R2 | A | 1200 it (84.3) | 0.869 | 0.462 | - | - | 0.90 | 0.886 / 0.805 / **0.843** |
| R2r | A, new seed | 2000 it (84.4) | 0.869 | 0.477 | -0.000 (-0.021 to +0.027) | +0.014 (+0.004 to +0.028) | 0.80 | 0.809 / 0.828 / 0.818 |
| R2b G | A x 3.59 | 400 it (83.3) | 0.856 | 0.467 | -0.013 (-0.038 to +0.018) | +0.005 (-0.011 to +0.023) | 0.70 | 0.785 / 0.828 / 0.806 |
| R2b E | white-balanced + sRGB | 400 it (82.3) | **0.885** | **0.511** | +0.015 (-0.013 to +0.055), 82% | **+0.049 (+0.029 to +0.071)**, 100% | 0.75 | 0.815 / **0.862** / 0.838 |
| R2b H | x 3.75 + sRGB (float) | 400 it (84.5) | 0.861 | 0.484 | -0.008 (-0.038 to +0.030) | +0.022 (-0.000 to +0.046) | 0.80 | 0.859 / 0.820 / 0.839 |

- Run-to-run noise (R2 vs R2r, same recipe): AP50 equal, mask AP +0.014, test F1 0.843 vs 0.818 (the val-chosen
  threshold moved 0.90 -> 0.80). The paired CIs only resample test frames, not training seeds: differences inside
  ~0.015 mask AP / ~0.025 F1 are noise.
- Brightness alone does not help a fine-tuned model: G (linear, after rounding) and H (gain + sRGB) are within noise.
  R0's +0.12 AP50 from brightening disappears once the model is fine-tuned.
- E looked like the only candidate past the noise (mask AP +0.049), **but two more seeds per input (2026-11-12) show
  it was mostly a favourable first seed**: over three seeds each, E vs A is +0.005 AP50 and +0.015 mask AP, within the
  seed spread (see "Initial-results report"). E differs from G / H in having no clipped pixels, more 8-bit levels in
  crowns and grey (white-balanced) bare ground.
- All three bright inputs peaked at the first evaluation (400 iterations); only that checkpoint is kept.
- Seeds: done (three per input on E and A, 2026-11-12). Onboard, E needs its fixed constants
  (`frames/band_combos.json`: gains, white point, sRGB) applied to the DLS-normalised reflectance.
- E first ran out of GPU memory with three trainings in parallel (12 GB; the validation-loss pass runs at full frame
  size) and was rerun alone (`train_manual/run_E_finetune_oom.log`).

### Initial-results report: R0, R1, R2, R3 on image set E (2026-11-12; R3 replaced R4 on 2026-11-13)

Report doc (claude.ai): https://claude.ai/artifact/BBAvBhe3VQQSymfrXUKTEB (research questions: accuracy and adaptation,
multispectral input, Jetson feasibility). Runs from `train_manual/run_init_E.sh` (+ `run_init_E_s2.sh`,
`run_seeds3.sh`); outputs in `init_report/` (log `run_init_E.log`, paired tests, `metrics_table.*`, `all_runs.md`;
`train_manual/init_E_tables.sh` regenerates them). New runs: R1_scratch_E / R1_scratch_A (`train_manual/{E,A}_scratch`),
R2b2 / R2b3 on E and R2r3 on A (`{E,A}_finetune_s{2,3}`), R4_distill_E5 (`E5_distill_s12` stages 1-2 with teacher R2b E
and `pseudo_R2bE.json`, 1708 crowns at 0.75; stage 3 `E5_distill`). R0 on E is the existing `eval_3bands/test/R0_zeroshot_E`.
On 2026-11-13 the user switched the report's RQ2 model from R4 to R3: R3 on E5, three seeds (`train_manual/run_R3_E5.sh`
-> `E5_finetune{,_s2,_s3}`, runs R3_finetune_E5 / R3s2_finetune_E5 / R3s3_finetune_E5; R3's recipe = R2's with a 5-band
first layer whose 680 / 900 nm weights start at zero). R4 stays in `all_runs.md` only.

| Run | Input | Test AP50 | Mask AP | Threshold | P / R / F1 | Best checkpoint |
|---|---|---|---|---|---|---|
| R0 pretrained | E | 0.750 | 0.403 | 0.45 | 0.592 / 0.774 / 0.671 | - |
| R1 scratch | E | 0.778 | 0.351 | 0.80 | 0.823 / 0.747 / 0.783 | 7600 of 8000 it (val 74.8) |
| R1 scratch | A | 0.754 | 0.361 | 0.65 | 0.696 / 0.755 / 0.724 | 7200 of 8000 it (val 74.1) |
| R2 seeds 1 / 2 / 3 | E | 0.885 / 0.867 / 0.883 | 0.511 / 0.463 / 0.496 | 0.75 / 0.85 / 0.85 | F1 0.838 / 0.826 / 0.837 | 400 / 1200 / 800 it |
| R2 seeds 1 / 2 / 3 | A | 0.869 / 0.869 / 0.881 | 0.462 / 0.477 / 0.486 | 0.90 / 0.80 / 0.75 | F1 0.843 / 0.818 / 0.827 | 1200 / 2000 / 1200 it |
| R3 seeds 1 / 2 / 3 | E5 | 0.850 / 0.895 / 0.878 | 0.480 / 0.509 / 0.496 | 0.75 / 0.70 / 0.80 | F1 0.810 / 0.837 / 0.818 | 2000 / 400 / 400 it |
| R4 distilled (dropped from the report) | E5 | 0.868 | 0.469 | 0.80 | 0.755 / 0.874 / 0.810 | 4000 it (val 84.6) |

- **RQ1**: fine-tuned R2 is clearly best. Vs the mean of its three E seeds (`paired_seeds.py`): R0 -0.128 AP50 / -0.087
  mask AP, R1 -0.100 / -0.139, all significant, and also vs the weakest seed. R0 outlines better than R1 (mask AP
  +0.052) but makes 139 false crowns at its threshold (R2 ~47). R1 used nearly the whole 8000-iteration budget.
- **RQ2 (R3, current)**: R3 on E5 equals R2 on E over three seeds each (`init_report/seeds_R3_vs_R2.txt`): AP50 0.874
  vs 0.878 (-0.004, -0.011 to +0.005), mask AP 0.495 vs 0.490 (+0.005), F1 0.822 vs 0.834; R3 seed spread 0.044 AP50.
  First-layer norms for 680 / 900 nm stay at 0.003-0.010 (visible 0.46-0.74); blanking 680 + 900 nm moves AP50 by
  <= 0.003 (0.852 / 0.893 / 0.881); blanking the visible bands leaves no detection >= 0.05. R3 on E5 vs on D (seed 1):
  AP50 -0.021 (n.s.), mask AP +0.028 (+0.004 to +0.055). Recall on the darkest third of crowns (`recall_by_shade.py`,
  900 nm relative to the frame's vegetation median; dark third median sunlit fraction 0.45): R3 0.724 vs R2 0.747.
- **RQ2 (R4, dropped)**: R4 on E5 is inside R2's seed range (vs the three-seed mean -0.010 AP50, n.s.; -0.021 mask AP; vs seed 2
  +0.002 / +0.006): no gain from 680 / 900 nm. First-layer filter norms 0.042 / 0.030 for 680 / 900 nm vs 0.45-0.73
  for the visible bands. Blanking 680 + 900 nm (per-frame mean): AP50 0.868 -> 0.868, mask AP 0.469 -> 0.467; blanking
  the visible bands: 0.746 / 0.327 (R4 on D: 0.392), so distillation taught the NIR path to find crowns, but the model
  ignores it when visible bands are present. R4 on D fed E5 without retraining scored 0.884 / 0.513 (one-off check).
- **E vs A** (`init_report/paired_E_vs_A.txt`, `seeds_E_vs_A.txt`): R0 +0.085 AP50 / +0.098 mask AP (significant);
  R1 +0.025 / -0.010; R1 E vs 5-band D -0.008 / +0.002; R2 three seeds each +0.005 (-0.008 to +0.022) / +0.015 (+0.002
  to +0.029; frame resampling only; across seeds t = 0.77 / 0.95, n.s.), F1 0.834 vs 0.829; R4 E5 vs D +0.029 /
  +0.006; R3 E5 vs D see RQ2. E helps only the untrained model; keep it (never worse, ~20 ms per capture on the Orin). R2's seed spread on E is 0.049 mask
  AP (A: 0.024), so single-run differences below ~0.05 mask AP are not conclusive.
- **RQ3**: all four fit the 1 s interval on the Orin Nano with every capture processed; see "jetson_bench_e on the
  Orin Nano" under "Onboard timing". Desktop check of the same bundle (300 proposals): detection 43-48 ms, pipeline
  93-113 ms per capture, so the Orin is ~5x slower overall and ~8x in detection.

- **Comparison figures for the report (2026-11-13, `init_report/comparison_images/`,
  `init_report/make_comparison_images.sh`)**: the figures of `init_results/results_e/comparison`, with the user's panel
  titles and no figure title. 15 frames plus `overview.jpg` (frames 0007, 0013, 0040, 0019).
  - Built with `compare_test.py --no-title --titles=...`; the counts read "N Crowns" / "N Matched, N False, N Missed".
  - The titles use the user's naming, not the run names. R0 = R0 on E, R1 = R2b E, R2 = R3 on E5 (seed 1);
    "Input A" = frame E, "Input B" = E5.
  - The user's R2 title says "Random (Channel 4-5)", but `train_frames.py` zeroes the 680 / 900 nm first-layer weights
    of the fine-tuned 5-band models (R3); detectree2 alone would leave them random. Flagged to the user; kept as asked.

- **Label audit (2026-11-13, `scripts/label_audit.py`, `init_report/label_audit/`)**: the test labels miss crowns.
  Hand labels cover 70% of interior pixels but 46% within 15 px of the frame edge (vegetation ~91% everywhere),
  although the rules say to label crowns cut by the edge.
  - Candidates: cleaned crowns at each run's val threshold that match no label and lie > 50% outside every label, from
    10 runs (R0 E, R1 E, R2 E x3, R3 E5 x3, R2 A, R3 D) -> 90 objects (`candidates.json`, `sheet_1..6.jpg`).
  - **The user chose 21 to add**: c001, c004, c006, c009, c010, c011, c013, c014, c028, c036, c039, c042, c043, c051,
    c062, c074, c075, c077, c078, c081, c084 (14 at the frame edge, 7 inside) -> `decisions.json`. Claude's earlier
    review (70 accepted) is kept in `decisions_claude_review.json`, not used. 6 of the 21 (c006, c028, c074, c075, c081,
    c084) overlap existing hand polygons. Corrected set: `label_package/test/labels_coco_audited.json` (282 crowns).
  - After post-processing (`labelset_table.py` -> `postprocessed_R0_R2_R3.md`; AP on overlap-removed crowns, P / R / F1
    at the val threshold), hand (261) -> audited (282): R0 AP50 0.710 -> 0.724, F1 0.671 -> 0.690; R2 E x3 0.872 ->
    0.876, F1 0.834 -> 0.849 (P 0.872, R 0.827); R3 E5 x3 0.867 -> 0.870, F1 0.822 -> 0.835. R3 - R2 over seeds
    (raw AP, `seeds_R3_vs_R2_audited.txt`): AP50 -0.002, mask AP +0.006. Raw-AP rescore of all 10 runs: `rescore.md`.
  - Added crowns found (of 21): R2 E 14 / 13 / 12, R3 E5 13 / 12 / 12, R0 13, R1 8, R3 D 12, R2 A 6 (threshold 0.90).
    The user's observation (R3 finds crowns the labels missed) holds for R3 on D vs R2 on A, not for R3 vs R2 in general.
  - Threshold sweep on the audited labels (`threshold_sweep_audited.txt`, mean of seeds): R2 F1 peaks near 0.8 (0.844;
    dark-third recall 0.730); 0.7: 0.840 / 0.755; 0.6: 0.829 / 0.787; 0.5: 0.816 / 0.812. R3 the same. Dark crowns
    matter for tracking (user), so ~0.6-0.7 is a reasonable onboard threshold; choose it on audited val labels.
  - Pitfall: pycocotools `loadRes` adds a numpy `bbox` to the result dicts in place; pass a copy when scoring the same
    predictions twice.
  - Paper naming (user, 2026-11-13): in the user's report R2 (fine-tuned, E) is called **R1** and R3 (5 bands, E5) **R2**;
    the scratch model is left out. Figures and the LaTeX results table use that naming; the claude.ai report doc keeps
    R0-R3. Labels in figures: just "Hand labels", no distinction between hand-drawn and audit-added crowns.
  - Figure (`figure_compare_runs.py label_package/test/labels_coco_audited.json frames/E init_report/figures <frame>
    R0=eval_3bands/test/R0_zeroshot_E R1=eval_test/R2b_finetune_E R2=eval_test/R3_finetune_E5 --plain-labels
    "--labels-name=Hand labels" [--legend]`): one row, 7 in wide. `init_report/figures/0012SET_IMG_0077.{png,pdf}`
    (the frame closest to the test-set F1 of all three; also `_legend`), `0012SET_IMG_0007` (largest differences),
    `all/` (every test frame); counts in `<frame>_counts.txt`.
  - Preprocessing figure (`figure_preprocessing.py outputs/frames_meta.json ../detectree2/datasets frames 0012SET_IMG_0077
    init_report/figures`): `init_report/figures/0012SET_IMG_0077_preprocessing.{png,pdf}`, 7 in wide; its last panel
    matches frames/E within 1 level.

## Post-processing in use (2026-11-07)

In the order applied to one frame (all in `crown_postprocess.py` unless noted):

| Step | What | Settings | Effect on the test frames |
|---|---|---|---|
| 1. Score cut-off inside the model | `ROI_HEADS.SCORE_THRESH_TEST` = the operating threshold, so masks are made only for kept crowns | Chosen on validation: R2 0.90 (R0 0.45, R1 0.65, R3 0.85, R4 0.90, R5 0.80, Y1 0.40 tidied, Y2 0.35) | Same crowns as cutting afterwards; avoids pasting ~100 full-size masks |
| 2. Box NMS, proposals | detectron2 defaults | NMS IoU 0.5; 1000 proposals (300 gives the same test crowns) | - |
| 3. Mask binarisation | Mask R-CNN: 28x28 probabilities resized into the box, > 0.5. YOLO: 32 prototypes at 1/4 resolution, full-resolution (`retina_masks`), > 0.5 | - | - |
| 4. Tidy masks | `tidy_mask`: keep the largest piece, fill holes (closing optional) | close_px 0 (0, 7, 15 px give the same val F1) | YOLO pieces Y1 60% / Y2 37% -> 0%, holes 12% / 3% -> 0%; AP50 -0.005 / +0.004 (noise); R2 unchanged. ~2-3 ms per crown here (full-frame arrays; crop-only would be faster) |
| 5. Overlap removal | `clean_masks`: mask NMS (IoU > 0.3 or > 60% inside a better crown -> drop), contested pixels to the higher score, drop crowns left with < 50% of their area or < 1600 px | Not tuned | Double-counted pixels 3-20% -> 0%; F1 at 0.5 up for every model; 8 ms per frame (was 126-164 ms with RLE conversions; identical output on 60 frames) |
| 6. Polygons (pseudo-labels, exports) | `pseudo_labels.py`: largest outer contour, simplified by 1 px, >= 1600 px | - | - |
| 7. Index pixels | NDVI over all crown pixels; PRI over sunlit vegetation (NDVI > 0.3, 900 nm > per-frame Otsu threshold) | Otsu thresholds 0.10-0.13 reflectance-like | See below |
| 8. Cross-frame merging | Planned: merge the same tree across overlapping frames | - | Not built yet |

**Sunlit pixels** (R2's 237 test crowns, reflectance reconstructed from the 8-bit frames, so approximate): crowns are a
median 69% sunlit (5% of crowns < 30%). Within every crown, shaded foliage has higher PRI than sunlit foliage (median
+0.021, all 237 crowns), three times the PRI spread between crowns (0.0071); whole-crown PRI correlates -0.35 with the
crown's sunlit fraction, sunlit-only PRI +0.06. So PRI must be compared over sunlit pixels only. Figure:
`eval_test/sunlit/0012SET_IMG_0098_sunlit.jpg` (yellow sunlit, blue shaded; a dead tree is 0% sunlit vegetation).

**Labels: whole outer crown outlines.** Labels are clean (1-2% of hand polygons self-intersect, 0% of pseudo-labels);
YOLO's fragments come from its prototype masks (fixed by step 4). Keep labelling outer crown outlines, not circles
(misplace crowns), branches (costly, beyond what the models resolve: Mask R-CNN has 28x28 cells per crown) or sunlit
patches only. Sunlit-only polygons would drop dead / shaded crowns (the targets; whole-crown NDVI flags them), change
with sun and view angle between the 4-5 overlapping frames (breaking cross-frame merging) and be patchy shapes the
models cannot represent. 900 nm would help a network learn sunlit areas, but that only relearns step 7's threshold:
use 680 / 900 nm in the index step. Figures: `eval_test/compare_yolo_tidy/`.

## Onboard timing (S0) and the Jetson bundle

S0 = R2 unchanged, leaner inference: cut-off 0.90 inside the model, fast `clean_masks`, CPU stages in float32, 680 nm
skipped (not used downstream), fixed-point remap tables. Per capture on the RTX 4070 (`jetson_bench.py pipeline`):
read 5 ms, reflectance 18 ms, alignment 10 ms, pseudo-RGB 12 ms, detection 58-61 ms, overlap removal 8 ms, NDVI / PRI
20 ms; total ~110-140 ms (was ~560 ms). Crowns identical to R2's (agreement F1 1.000), test F1 0.843; pseudo-RGB within
1 level of the training frames. `jetson_bench.tar.gz` (325 MB; `jetson_bench/README.md` for the Jetson steps) holds the
model, 15 test frames, 5 raw captures, remap tables and desktop results.

**Jetson Orin Nano results (2026-11-09, `jetson_bench_results_orin/`)**: JetPack 6.2.1 (L4T R36.4.4), torch 2.8.0,
CUDA 12.6, detectron2 from source (`requirements_orin.txt`), **15 W power mode**, plain PyTorch FP32 (no TensorRT).

| Stage (median ms per capture) | Orin, 1000 proposals | Orin, 300 proposals | RTX 4070 |
|---|---|---|---|
| read 4 TIFFs / reflectance / align / pseudo-RGB | 7 / 17 / 12 / 17 | 7 / 17 / 12 / 17 | 5 / 16 / 8 / 10 |
| detection (R2, cut-off 0.90) | 412 (p90 415) | 347 (p90 351) | 56-57 |
| overlap removal / NDVI + PRI | 13 / 46 | 13 / 45 | 8 / 25 |
| **total** | **524** | **458** | 126-129 |

- Same crowns as the desktop at both proposal counts (agreement F1 1.000, median IoU 0.9997); test F1 0.843; pseudo-RGB
  within 1 level of the training frames. 300 proposals saves ~65 ms with identical test crowns: use 300 onboard.
- Fits the 1 s interval with every frame processed (~0.5 s spare); detection is ~7x the RTX 4070 and ~75% of the
  total. CPU stages ~110 ms, so overlapping them with the next capture's detection would leave ~350 ms per capture.
- tegrastats: GPU 93-99% during detection, board input ~12 W (peak 12.6 W), max 57 C, RAM peak 5.7 / 7.6 GB (shared
  CPU/GPU; 0.67 GB swap already in use before the run). Untested headroom: 25 W / MAXN SUPER mode (higher GPU clock),
  FP16 / TensorRT.

**Bundle for R0 on E, R2b E, R4 (rebuilt 2026-11-11 for the init_results set; `jetson_bench_init/` +
`jetson_bench_init.tar.gz`, 879 MB; not yet run on the Jetson).**
- Built by `make_jetson_bench_init.py outputs/frames_meta.json ../detectree2/datasets frames jetson_bench_init
  r0=eval_3bands/test/R0_zeroshot_E r2=eval_test/R2b_finetune_E r4=eval_test/R4_distill_D`.
- Each model's weights, config, input and val-chosen threshold come from its score folder. R0 has no config, so
  detectree2's defaults are dumped to `config.yaml` (as `score_test.py` builds them).
- The bundle ships the stored test frames for each input the models read: `frames/E` PNGs, and `frames/D` as `.npy`
  so the Jetson needs no rasterio. `two_branch.py` (R5's backbone) is included.
- Raw captures and remap tables are identical to `jetson_bench/`. `meta.json` adds E's constants from
  `frames/band_combos.json`: bands B / G / R 528 / 570 / 645, gains 20.582 / 2.115 / 3.296, white point 1.4922, sRGB.
- `jetson_bench_init.py <model>`: the `jetson_bench.py` test, one model per process. Inputs A, E and D:
  - **E from raw:** reflectance x gain / white, clipped, then sRGB through a 4096-entry lookup table. Within 1 level
    of `frames/E`; about 10 ms on the desktop CPU.
  - **D:** all five TIFFs read; the 8-bit stack goes to the model as float32 (as `score_test.py`).
  - **Agreement check:** against that model's desktop crowns at the same proposal count (`reference/<model>_p<N>.json`).
  - **Output:** the JSON has `jetson_bench.py`'s layout, so `metrics_table.py --jetson` reads it.
- `run_bench.sh <out_dir> [--save-reference]` runs every model in `models/` at 1000 and 300 proposals, then
  `bench_table.py` (`<out_dir>/table.md`). Jetson steps: `jetson_bench_init/README.md`; results go back in
  `results_orin/`.
- **Desktop check** (`results_rtx4070/`): at 1000 proposals every model reproduces its scored test result.
  - R0 on E: 341 crowns, F1 0.671.
  - R2b E: 276 crowns, F1 0.838.
  - R4: 231 crowns, F1 0.841.
- **Desktop detection / pipeline ms** (1000 / 300 proposals):
  - R0: 48 / 46 detection, 103 / 99 pipeline.
  - R2b: 46 / 44 detection, 98 / 96 pipeline.
  - R4: 48 / 49 detection, 107 / 105 pipeline.
  - Network input stage: E 10-11 ms, D 12 ms.
- **300 proposals:**
  - R0: 337 crowns, F1 0.669.
  - R2b: 275 crowns, F1 0.840 (one false crown fewer).
  - R4 is unchanged.
- **Input checks:** E within 1 level of `frames/E`. D within 2 levels of `frames/D`: the 2-level differences are in
  900 nm only, 0.001% of pixels (fixed-point remap rounding).
- **First version** (earlier on 2026-11-11, replaced): R0 on A, R1, R2, R5. At 1000 proposals it also reproduced the
  scored results. 300 proposals changed R0 (F1 0.640), R1 (0.773) and R5 (0.840) slightly, R2 not at all.

**jetson_bench_e on the Orin Nano (2026-11-12, `jetson_bench_e_results_orin/results_orin/`: `table.md`, per-run JSON
and tegrastats logs, `run_notes.txt`)**: the initial-results models R0-E, R1-E, R2b E, R4-E5; same board, venv and
software as the 2026-11-09 run (L4T R36.4.4, torch 2.8.0, CUDA 12.6), 15 W, `jetson_clocks` on; ~2.2 GB RAM already
in use (desktop session, VS Code server). Bundle built by `make_jetson_bench_init.py ... jetson_bench_e r0=... r1=...
r2=... r4=...` (in `run_init_E.sh`); README `jetson_bench_e/README.md`. 300 proposals:

| Model | Test F1 (agreement) | Detection ms (p90) | Pipeline ms | Spare in 1 s | RAM peak MB (+ run) | Torch reserved MB | Power busy / peak W | GPU % | Max C |
|---|---|---|---|---|---|---|---|---|---|
| R0 on E | 0.673 (0.997) | 367 (398) | 493 | +507 | 5124 (+1393) | 1360 | 11.6 / 12.6 | 95 | 56 |
| R1 on E | 0.776 (1.000) | 344 (354) | 469 | +531 | 5243 (+1522) | 1260 | 11.5 / 12.4 | 91 | 58 |
| R2b E | 0.840 (1.000) | 354 (374) | 477 | +523 | 5506 (+1793) | 1414 | 11.7 / 12.6 | 94 | 58 |
| R4 on E5 | 0.813 (1.000) | 372 (394) | 526 | +474 | 5414 (+1692) | 1130 | 11.6 / 12.6 | 92 | 58 |

- 1000 proposals: detection 420-466 ms, pipeline 544-590 ms; 300 saves 64-119 ms per capture, test F1 within 0.003
  (R1 0.007). Crowns match the desktop's (agreement F1 1.000, median IoU 0.9998; R0 0.997); input within 1 level (E5 2).
- CPU stages ~120 ms per capture: read 7, reflectance 17, align 12, network input 29 (E lookup table; E5 53), overlap
  removal 13-17, NDVI / PRI 45-47. R2b E 477 ms vs R2 on A 458 ms (2026-11-09): E's input costs 29 ms vs A's 17.
- R1 (R-50 GN, 45M) is not faster: the scratch recipe's box head has 4 conv layers + GN per proposal and GN
  throughout (R2: 2 FC layers, frozen BN), so it is the slowest at 1000 proposals (466 ms).
- No swap used; peak RAM 5.1-5.5 of 7.6 GB. The board shell's `LD_LIBRARY_PATH` pointed at another torch build and
  broke `import torch` in the bench venv; it was unset for the run only (`run_notes.txt`).

### Tree mapping: GPS and attitude accuracy (2026-11-13; scratch scripts, not kept)

- Metadata per band TIFF: GPS lat / lon / altitude, `DateTimeOriginal` + `SubSecTime`, and the sunlight sensor's
  attitude: XMP-DLS `Yaw` / `Pitch` / `Roll` (radians) and XMP-Camera `IrradianceYaw` / `IrradiancePitch` /
  `IrradianceRoll` (degrees), also `MicaSense:PressureAlt`. `outputs/frames_meta.json` does not keep them (use exiftool,
  or `neural_micasense_analyser.parse_tiff`, which reads them).
- These flights captured every 2.0 s (median; 1-6 s), not 1 s; consecutive captures are ~6.5 m apart (~80% overlap).
- GPS vs image registration of consecutive captures (21 of 348 pairs registered reliably; indicative): with GPS + DLS
  yaw, camera vertical (as `build_geo`), the predicted shift is off by 1.9 m median (p90 3.0 m). A constant
  camera-to-DLS yaw offset of roughly +7 to +11 deg (per-pair median +7.4, IQR +4 to +12; same sign over all flights
  and headings) cuts it to ~1.5 m (p90 2.5 m). Moving the image centre by pitch / roll (H tan(tilt)) does not help
  (camera possibly gimballed, or DLS attitude not the camera's), as the earlier tracker test found.
- So GPS + attitude is a prior (gate ~3-4 m), not enough to tell neighbouring crowns (3-6 m apart) apart: the GPS-only
  tracker (`--track`) fragmented 2201 sightings into 827 trees (~450-550 expected). Plan: align each capture's crown
  pattern to the map (RANSAC on centroids within the GPS gate), then match polygons by IoU.
- Image registration notes: phase correlation on raw 900 nm locks to zero shift (a pattern shared by all frames);
  on gradient images with a Hanning window it works but with weak responses; ORB / SIFT keypoints register only part
  of the pairs on canopy. Crowns themselves are the better features.
- Scale check: image shift (at the assumed 3.3 cm/px) 6.44 m vs GPS 6.66 m per pair, i.e. ~3.4 cm/px at the canopy
  (camera ~49 m above the canopy); the GPS-to-image motion ratio can estimate the scale online.

### Tree identification across frames: proposed method (discussion 2026-11-20; nothing built yet)

**Principle.** GPS + yaw places a crown 1.5-2 m off (p90 2.5-3 m), but neighbouring crowns are 3-6 m apart. So the
absolute geotransform can only narrow the search (gate ~3-4 m, ~120 px). Telling neighbours apart needs the relative
alignment, which the crowns themselves give: about 15 crowns per capture, ~12 shared with the previous capture at 80%
overlap. The crown pattern is the fingerprint.

Per capture:
1. **Geotransform each crown centroid** (pinhole camera on a canopy plane).
   - Undistorted, cropped frame: focal length from `K_new`, principal point shifted by the crop offset
     (`prep_report.json`).
   - Camera-to-canopy distance H = altitude above home (`PressureAlt` or GPS) - canopy height. Refine H online from the
     ratio of GPS motion to image motion (~3.4 cm/px measured).
   - Rotate by DLS yaw + a camera-mount offset (~+7 to +11 deg, estimated), then add the GPS position (+ an estimated
     GPS lag).
   - Assume a nadir camera: correcting for pitch / roll did not help.
2. **Register the capture to the map, not only to the previous frame**, so errors do not accumulate.
   - Project nearby map trees into the frame.
   - RANSAC a 2D similarity (2-point hypotheses; rotation within ~±10 deg, scale within ~±10%) between detected
     centroids and map trees inside the GPS gate. Inlier tolerance ~0.5-1 m.
   - This corrects the capture's pose to decimetres relative to the map.
3. **Associate crowns to trees.**
   - Hungarian assignment on aligned centroid distance + (1 - polygon IoU in ground coordinates), gated at ~1-1.5 m.
   - Allow one-to-two matches where a crown is split or merged differently between frames.
   - Crowns at the frame edge (truncated, biased centroids) are matched by IoU but do not move the tree's position.
4. **Update the map.**
   - A new detection is tentative and becomes a tree after 2 sightings.
   - Position = weighted mean of interior sightings (closer to the frame centre = higher weight).
   - Keep NDVI / PRI per sighting; report the best one (central, not at the edge, sunlit).
   - Merge trees closer than ~1 m with overlapping polygons.
   - Send each stressed tree once, when it leaves the view.
5. **Back-end adjustment** (separate process, every N captures, and offline over a whole flight): 2D least squares over
   per-capture pose (x, y, yaw, scale), tree positions, the global yaw offset and the GPS lag. GPS fixes are priors,
   crown centroids the observations.

Complications:
- **Relief displacement:** a crown above the canopy plane appears shifted outward by r x dh / H. A tree 5 m above
  the canopy, 20 m from the frame centre at H = 49 m, shifts ~2 m. So keep tolerant gates and weight near-nadir
  sightings. The parallax over a tree's 4-5 sightings can also estimate each tree's height.
- **Dark crowns:** they must be detected (operating threshold ~0.6-0.7) because they anchor the pattern even when
  unusable for PRI.
- **Compute:** RANSAC + Hungarian on ~15 crowns takes milliseconds, within the ~0.5 s spare per capture on the Orin.

**No new model training is needed (user's question, 2026-11-20).** Everything above is post-processing on the
detector's crowns.
- Geotransform = camera geometry (`K_new`, crop offset, H, heading, GPS); registration = RANSAC; association =
  Hungarian assignment; back-end = least squares.
- The mount yaw offset, GPS lag and scale are calibration values estimated from flight data (the existing flights
  suffice), not learned.
- What the detector must deliver: the same crowns, consistently from frame to frame, including dark ones. That needs
  the lower operating threshold (~0.6-0.7), and possibly retraining on the audited labels for edge / dark recall.
- A learned appearance descriptor for re-identifying crowns would only be needed if the crown pattern proves
  ambiguous (e.g. uniform plantation rows); nothing indicates that so far.

**First step: offline prototype on `onboard_replay/0012SET/`** (R2 on A, 142 captures).
- Provenance (checked 2026-11-20): made 2026-11-10 13:04 by another session with
  `neural_micasense_analyser.py replay` on `../detectree2/datasets/0012SET`.
  - Bundle `jetson_bench`: its weights are identical to `A_finetune/model_3.pth`, i.e. R2 on frame A, not R2b E.
    Settings: threshold 0.90, 300 proposals, no tracking, no panel calibration (`settings.json`).
  - The onboard script only builds input A so far, so a replay with R2b E needs the E input added first.
  - The run wrote to that session's `/tmp` scratchpad (`.../7c065e72-.../scratchpad/replay/notrack`) and was copied
    here. The `--track` run (the 827 trees) exists only in `.../replay/track` there, which `/tmp` can lose.
- Inputs: `crowns.csv` (2201 crowns: centroid row / col, area, score, edge flag, NDVI), instance masks
  `crowns/*_labels.png`, and GPS / altitude / yaw / pitch / roll / gsd per capture in `frames.csv`.
- Measures:
  - Unique trees, against 827 from the GPS-only tracker and ~450-550 expected.
  - Sightings per tree (expected 4-5).
  - Spread of each tree's aligned sightings.
  - Identity switches on a few hand-linked sequences.
  - Absolute position check against the Pix4D mosaic (flights 0010 / 0011 only).

**Geotransform on the 15 test frames: prerequisites (checked 2026-11-20; nothing run yet).** The frame PNGs carry no
coordinates and no stored centroids, but every input exists:

| Input | Source |
|---|---|
| Crown centroids | Computed from the masks in `eval_test/<run>/predictions_clean.json` (R2b E: 276 crowns at 0.75) |
| Hand-labelled trees (for checking) | Polygons in `label_package/test/labels_coco{,_audited}.json` |
| GPS lat / lon / altitude, time | `frames/manifest.csv` |
| Yaw / pitch / roll, `PressureAlt`, `SubSecTime` | Raw TIFF EXIF (`exiftool` is installed; DLS `Yaw` / `Pitch` / `Roll` in radians); already extracted for the 0012SET captures in `onboard_replay/0012SET/frames.csv`; not in `manifest.csv` or `frames_meta.json` |
| Camera geometry of the frame | `frames/prep_report.json`: `K_new` fx / fy 1431.0 / 1439.0 px, principal point (632.5, 491.3), crop (x0 1, y0 25). Principal point in frame pixels: (631.5, 466.3) |
| Camera-to-canopy distance H | Uncertain (see below) |
| Camera-mount yaw offset | ~+7 to +11 deg (estimated earlier); to be refined |

- **H is the weak input.**
  - No take-off altitude is recorded. Flight 0012SET's lowest capture is at 229.4 m GPS altitude, and the test frames
    are at 275.2-278.8 m (about 48 m above it).
  - The measured image scale, ~3.4 cm/px at the canopy (GPS vs image motion), implies ~49 m to the canopy, so the
    lowest capture is not the ground and the tree height is unknown.
  - Calibrate H from the scale (H = GSD x fx), not from home altitude - tree height.
- **A single-frame geotransform already exists:** `build_geo()` / `pixel_to_gps()` in `neural_micasense_analyser.py`,
  carried over from `sif_analyser`, which filled lat / lon in `onboard_replay/0012SET/crowns.csv`. Its limitations:
  - It uses the nominal focal length (5.5 mm / 4.8 mm sensor, ~1467 px) instead of `K_new` (1431 px): ~2.5% scale.
  - It takes the image centre as the principal point: ~11 px (~0.4 m) off.
  - It applies no mount yaw offset and no pitch / roll. Frame 0007 is tilted (pitch -17 deg, in a turn).
  - In the replay, home = the flight's lowest capture and tree height 0, giving GSD 3.26 cm/px.
- **Test frames overlap, which gives a direct check.** They were picked >= 20 m apart, and the footprint is
  ~42 x 31 m.
  - Along a flight line: 0007 -> 0010 -> 0013 -> 0016 -> 0019 -> 0022, 0040 -> 0043 -> 0046, 0073 -> 0077,
    0094 -> 0098, 0137 -> 0140.
  - Across lines: 0016 <-> 0137 and 0046 <-> 0098 (~20 m).
  - Some hand-labelled trees therefore appear in 2-3 test frames. The ground distance between a tree's geotransformed
    positions measures the geotransform's accuracy directly.
  - For frame-to-frame identification, the full replay sequence (every capture) remains the better test.
- **Feasibility check on the test frames alone (2026-11-20; scratch script, not kept).** Geotransform of R2b E's
  crowns (threshold 0.75, 15-24 per frame); H from the scale (0.034 x 1431 = 48.7 m); DLS yaw from the raw EXIF
  (`exiftool -n`; some values come back as strings).
  - The 15 frames give 22 pairs with centres < 30 m apart, but each pair shares only ~30% of its area (3-6 crowns).
  - The best translation for each pair matches only 1-4 crowns within 1 m, which chance alone produces at this crown
    density. Fitting one yaw offset + scale to the pair shifts leaves 3-10 m residuals (8 usable pairs).
  - So R2b E crowns on the test frames alone cannot give reliable IDs.
  - **Flight 0012SET was never used to train R2b E** (checked 2026-11-20).
    - `train_manual/split.json`: test = all 142 captures of 0012SET; train (142) and val (71) are from 0010 / 0011.
    - R2b E's train / val labels: 16 frames (0010: 5, 0011: 11) and 11 frames (0010: 2, 0011: 9). All three seeds
      started from detectree2's `250312_flexi.pth`.
    - Only label-free image constants saw 0012 pixels: A's per-band 8-bit stretch and E's white balance / white point
      (sampled frames from every flight).
  - All 142 captures of 0012SET exist as `frames/E` (IMG_0007-IMG_0148; the test frames are among them).
    Consecutive captures are 6.5 m apart with ~80% overlap (~12 shared crowns); running R2b E on all of them is the
    way to reliable IDs.
  - Attitude seen in the EXIF: DLS yaw tracks the GPS track bearing (median difference -5.5 deg). DLS pitch reaches
    -23 to +28 deg on test frames, yet frames with very different pitch do not shift by H tan(pitch) (~15-25 m).
    So the camera is effectively nadir (gimballed, or the DLS attitude is not the camera's), as found on 2026-11-13.

### Geotransform and crown IDs on flight 0012 (2026-11-20; user's request: R2b E crowns only, no hand labels)

Folder `geotransform/` (`geotransform/README.md`). **Coordinates usable, crown IDs a draft, not reliable yet.**
- `geotransform/r2be_detections/`: R2b E run on all 142 captures of 0012SET (`frames/E`) by `scripts/predict_frames.py`
  (score_test.py's inference, then `clean_crowns`). 2559 crowns at threshold 0.75. On the 15 test frames these are
  identical to `eval_test/R2b_finetune_E` (276 crowns, mask IoU 1.000, same scores). 0012SET was never used to train
  R2b E.
- `geotransform/geo_tran_crown_and_gps/` from `scripts/geotransform_track.py` (was `geotransform_results/` until
  2026-11-21, renamed at the user's request):
  - `crowns.csv` (per sighting: image, crown_id, pixel centroid, area, edge, UTM / lat-lon registered and GPS-only).
  - `trees.csv` (per ID: position, sightings, images), `frames.csv`, `segments.csv`, `calibration.json`.
  - `crowns.geojson` / `trees.geojson`, `map.png`, and overlays on frame E: `overlays_test/` (15), `overlays_all/`
    (142).
  - `map.png` plots trees from all 142 captures but outlines only the 15 test footprints. `scripts/geotransform_maps.py`
    adds `map_all_footprints.png` (all 142 footprints, by segment) and `map_flight_path.png` (GPS path, direction
    arrows, start / end, test frames ringed) (2026-11-20).
  - The flight path shows several closely spaced back-and-forth passes over one ~40 m wide strip, so most trees are
    seen from several flight lines. That is why some IDs collect 15-26 sightings, and why cross-line linking matters
    for this flight.
- **Parallel passes of 0012SET (user's question, 2026-11-24; from `geo_tran_crown_and_gps/segments.csv` + GPS track
  bearings, scratch computation).** Main axis of the GPS track: 123 / 303 deg.
  - **Passes along the axis** (GPS track bearing, length, sideways position across the axis):

    | Captures | Direction | Length | Sideways position |
    |---|---|---|---|
    | 0007-0023 | NW 316 deg | 114 m | drifts 14 -> 37 m (13 deg off the axis) |
    | 0026-0047 | SE 118 deg | 162 m | 9-20 m |
    | 0050-0072 | NW 297-304 deg | 154 m | 20-32 m |
    | 0074-0097 | SE 119 deg | 168 m | 28-38 m |
    | 0098-0123 | NW 301-313 deg | 160 m | 0098-0109 at 27-30 m, then 0110-0123 drifts to 15 m (10 deg off) |
    | 0124-0133 | SE 118 deg | 60 m | 15-22 m; camera heading ~90 deg off the track (DLS yaw -150 deg) |
    | 0134-0141 | SE 108 deg | 35 m | drifts 15 -> 0 m (15 deg off); flown backwards (DLS yaw -60 deg) |

  - **Not along the axis:** turns 0024-0025, 0048-0049 and 0073; the return / transit 0142-0148 (192 deg).
  - The passes lie within one ~40 m band, only 6-19 m apart, while a footprint is 33 m across the track. So
    neighbouring passes overlap heavily, and every pass overlaps several others.
  - The online mapper's transect gate (`results/absorb_0012SET/captures.csv`, `mapping`) mapped 0011-0023, 0027-0047,
    0052-0072, 0074, 0076-0123, 0134-0135 and 0140-0141.
    - It treated 0124-0133 as localisation only: that pass is parallel, but the camera is turned ~90 deg.
    - It also skipped the first captures after each turn while its 4-capture motion check filled.
- **Captures 0074-0123 only (2026-11-24, user's request; `geotransform/run_74-123.sh`).**
  - The range covers one SE pass (0074-0097) and the NW pass back (0098-0123), with crowns and calibration from the
    whole flight. It was run with `geotransform_sift.py --range=0074-0123`, then maps, videos and
    `geotransform/comparison_74-123.md`.
  - Folders: `geo_tran_sift_E_74-123/` (SIFT on frame E's three channels, as `geo_tran_sift_E`) and
    `geo_tran_orb_E_74-123/` (ORB-E3, as `geo_tran_orb_E`). 50 captures, 927 crowns.

    | Run | IDs | Consecutive pairs: feature / fallback / unlinked | Cross-line pairs registered | Wrong merges cross / within | Split IDs (twin < 1.5 m) | IDs after merging < 2 m |
    |---|---|---|---|---|---|---|
    | SIFT E | 382 | 42 / 1 / 6 | 13 / 86 | 10.0% / 2.0% | 18% | 319 |
    | ORB E | 414 | 31 / 10 / 8 | 6 / 86 | 6.2% / 0.0% | 20% | 330 |

  - Same trade-off as on the whole flight: SIFT links more (fewer IDs, twice the cross-line registrations), ORB makes
    fewer wrong merges. The wrong-merge rates rest on few pairs (300 and 208 cross-line same-ID pairs).
- **Calibration** (image motion of crowns vs GPS motion, 96 consecutive pairs): **2.64 cm/px, camera ~37.7 m above the
  canopy** (median ratio alone 2.74 cm/px), yaw offset **-7.6 deg**. Image up = forward (ground moves down the image),
  as `build_geo` assumes. The 3.4 cm/px of 2026-11-13 is not confirmed by this crown-based measurement. Median
  residual 52 px (~1.4 m) per pair.
- **Matching findings:**
  - Crown centroids of the same tree differ by > 1 m between consecutive captures (parallax: ~0.7 m for 5 m of height
    difference over one 6.5 m step; outline variation). With a 1 m tolerance only ~1.6 crowns per consecutive pair
    matched (927 IDs, worse than GPS-only).
  - Outline overlap after a shift matches a median 10 crowns per consecutive pair (IoU >= 0.3; 76% of those in both
    frames). But it is **not decisive**: chosen shift median 11 matches vs 8 at the best shift > 2 m away (ratio >= 2
    in 16% of captures), and in 36 of 128 steps the correction jumps > 2.5 m (~one crown spacing). The IoS >= 0.5
    rule for crowns cut by the frame edge lets many chance matches through.
  - Between flight lines (and across turns, 4-17 s gaps), outline-overlap counts are flat over shifts of +-8 m. No
    clear peak exists: crowns tile the ground and look alike. Only 1 segment pair aligned; the draft's cross-line links
    were made without alignment.
  - SIFT + RANSAC on frame E (570 nm channel, CLAHE) registers consecutive captures with only 5-14 inliers typically
    (some 59-72), some turns well (100-144 inliers, rotation as the heading change predicts), no cross-line pair (2-3).
- **Draft numbers (not validated):** 14 segments; 1150 within-segment tracks; 515 IDs after cross-segment linking;
  mean 5.0 sightings per ID, some up to 26 (chained links).
- **Inputs of `geotransform_track.py` (clarified for the user, 2026-11-20):** no image pixels. It uses only the
  detector's crowns (pixel centroids, outlines, edge flags), GPS lat / lon / alt, DLS yaw, EXIF time and the camera
  geometry. Images serve only as the detector's input and as overlay backgrounds; the SIFT test was a separate scratch
  diagnostic.
  - Crown-only matching is ambiguous because crowns look alike and tile the ground.
  - "Image matching on richer data" = register captures by pixel texture (feature points + RANSAC, or dense
    correlation), then match crowns by outline overlap under that alignment.
  - Richer than frame E's 8-bit 570 nm channel: 900 nm (most texture; ~158 levels on a test frame in `frames/D`),
    several bands, the float reflectance stack before 8-bit rounding, or raw 16-bit.
- **Terms:**
  - *Within-line (consecutive) linking:* the same tree in the next 1-4 captures of one pass (2 s apart, ~80% overlap,
    same heading).
  - *Cross-line linking:* the same tree seen again minutes later from another pass, often with reversed heading and
    15-25 m to the side (e.g. test frames 0016 / 0137, ~4 min and ~21 m apart).
  - On 0012SET the passes cover one ~40 m strip, so without cross-line linking a tree gets one ID per pass.
- **SIFT registration (2026-11-20, `geotransform/README.md` for the tables):**
  - **Input test** (`sift_test/`; accepted = >= 20 RANSAC inliers, within 10 m / 10 deg / 10% of the GPS + heading
    prediction, forward-backward < 5 px). Consecutive pairs accepted:
    - E570 50/131 (18 inliers);
    - D900 30/131 (13);
    - **D5 107/131 (96)**;
    - F900 24/131 (12);
    - F5 105/131 (81).
  - Turns: 2-4/10. Cross-line sample: 4-16/120. Test-frame cross-line pairs: 0/6 for every input.
  - All five bands, matches pooled, is what helps: 900 nm alone is no better than E's green channel, and float
    precision does not beat 8-bit D.
  - **ID runs** (`geotransform_sift.py`, `geo_tran_sift_{900nm,D5,F5}/`; `geo_tran_sift_900nm` was `geo_tran_sift_D900`
    until 2026-11-21). Each capture is matched to its 2
    predecessors + up to 4 overlapping earlier captures from other lines. Links: IoU >= 0.3 inside the common area;
    fallback = GPS prediction + shift search on interior crowns. IDs by union-find; positions by a per-capture
    least-squares shift.
    - D5: consecutive pairs 108 SIFT / 16 fallback / 17 unlinked; 172/450 cross-line pairs registered; 707 IDs.
    - F5: 106 / 19 / 16; 159/450; 687 IDs.
    - D900: 32 / 74 / 35; 66/450; 952 IDs.
  - **Comparison** (`comparison.md`, label-free, cross-line pairs = overlapping captures > 30 s apart):

    | Run | IDs | Seen once | Interior crowns linked to the previous capture | Cross-line same-ID overlap ok / not | Duplicates |
    |---|---|---|---|---|---|
    | crown-only | 515 | 117 | 66% | 5352 / 1519 | 53 |
    | SIFT D900 | 952 | 499 | 62% | 4366 / 424 | 316 |
    | SIFT D5 | 707 | 357 | 66% | 7027 / 742 | 138 |
    | **SIFT F5** | 687 | 342 | 67% | 7202 / 740 | 115 |

  - Five-band SIFT cuts wrong cross-line links (10% vs 22% of same-ID pairs not overlapping), and trees from the
    first pass reappear with their low IDs minutes later.
  - Remaining gaps:
    - ~1/3 of interior crowns are not linked to the previous capture.
    - 115-138 probable duplicates.
    - ~half of the IDs are single sightings, 59% of them edge crowns.
    - Many links are refused as conflicting: D5 found 3219, used 1852.
  - **Correction (2026-11-20, after the user's visual inspection; superseded 2026-11-21, see "Which ID run is best"):**
    on link quality, **D900 is the best of the
    three**. The comparison above mostly counted links.

    | Precision check | D900 | D5 | F5 |
    |---|---|---|---|
    | Links refused as conflicting | 20% | 42% | 40% |
    | IDs with >= 2 sightings | 453 | 350 | 345 |
    | Median spread | 0.76 m | 1.06 m | 1.06 m |
    | IDs with a sighting > 3 m from the mean | 13% | 21% | 21% |
    | Same ID on different passes, median distance between pass means | 0.95 m | 1.08 m | 1.13 m |

    - Why: five-band SIFT accepts many more alignments (cross-line 172 vs 66; second-neighbour 29 vs 3).
      - A similarity transform cannot model cross-line parallax (15-25 m baseline), so mapped outlines can overlap a
        neighbour.
      - Pooled five-band matches inflate the inlier counts.
      - The extra links contradict each other: union-find refuses 40%, and early wrong links merge neighbours and
        break chains.
    - D900 accepts only the clearest SIFT alignments, and links most consecutive pairs by the GPS-window fallback
      (+-60 px; consecutive GPS ~1.5 m, little parallax). That fallback is reliable, unlike the crown-only method's
      +-6 m search.
    - Next version: link consecutive pairs first (five-band SIFT or the GPS-window fallback) and fix those tracks.
      Then add cross-line links only between whole tracks, with several sightings agreeing and stricter alignment
      checks. Validate on hand-linked sequences.
  - **Desktop cost per capture** (frame D, 5 bands): 8000 features 661 ms + 1388 ms matching one partner; 2000
    features at half resolution 203 + 276 ms (37 inliers). Even that would be ~1.5-2.5 s on the Orin CPU, so onboard
    it needs the GPU (VPI) or the map back-end / post-flight.
- **How `geotransform_sift.py` decides two crowns are the same tree (explained to the user, 2026-11-20):**
  - GPS chooses the candidate pairs: 2 predecessors + up to 4 earlier captures from other passes with footprint
    centres < 22 m.
  - SIFT (on the run's input) gives the pixel transform A -> B. It is kept only if it agrees with GPS + heading (10 m /
    10 deg / 10%) and passes the forward-backward check.
  - Crown outlines of A are mapped into B and paired by outline IoU >= 0.3 inside the common area (outlines, not
    centroids).
  - Fallback for consecutive pairs only: GPS + heading mapping with a +-60 px shift search, scored on interior crowns.
  - Union-find makes the IDs.
  - In `geo_tran_sift_900nm`, 791 of 2013 links came from the GPS fallback (consecutive pairs 32 SIFT / 74 fallback /
    35 unlinked); in D5, 140 of 3219. `crowns.csv` `link_sources` and `pairs.csv` record it.
  - **Coordinates are at the crown's mask centroid** (mean row / col of all mask pixels, not the bounding box),
    through the camera model plus the per-capture least-squares shift.
  - A tree's position (`trees.csv`) is the weighted mean of its sightings (edge-cut sightings 0.2, their centroids
    being biased inward). Full outlines are in `crowns.geojson`.
- **SIFT on frame E, ORB on frame E and on 900 nm (2026-11-21, user's request).**
  - Code changes:
    - `sift_common.Features` takes `E3` (frame E, all three channels, matches pooled) and `ORB-<input>` (ORB, 8000
      features, FAST threshold 10, Hamming matching, same ratio test).
    - For E3 and every ORB kind, pooled matches whose two ends both fall within 2 px of an already kept match count
      once, so correlated channels do not inflate the inliers. D5 / F5 keep the old behaviour, so their inlier counts
      overstate the independent evidence.
    - In the ORB folders, `link_source` `sift` means the ORB registration.
  - **Registration test** (`geotransform/feature_test_E_orb/`; same pairs as `sift_test/`), consecutive pairs
    accepted (median inliers), turns, cross-line sample, test-frame cross-line pairs:
    - SIFT E3: 100/131 (45), 3/10, 11/120, 0/6.
    - ORB E3: 72/131 (24), 2/10, 7/120, 0/6.
    - ORB D900: 16/131 (8), 2/10, 3/120, 0/6.
  - So E3 nearly equals D5 / F5 (105-107) on consecutive pairs. ORB registers fewer pairs than SIFT on the same input.
  - **ID runs** (`geo_tran_sift_E/`, `geo_tran_orb_E/`, `geo_tran_orb_900nm/`). Columns: consecutive pairs feature /
    fallback / unlinked; cross-line registered; IDs.
    - SIFT E: 100 / 21 / 20; 127/450; 748 IDs.
    - ORB E: 74 / 38 / 29; 93/450; 858.
    - ORB 900 nm: 18 / 86 / 37; 46/450; 1037.
  - **Comparison of all seven runs** (`geotransform/comparison.md`, `compare_geo_runs.py`; 1724 cross-line capture
    pairs):

    | Run | IDs | Duplicates across passes | Linked to previous capture | Links refused | IDs >= 2 sightings | Median spread | Sighting > 3 m off | Pass means: median / share > 2 m |
    |---|---|---|---|---|---|---|---|---|
    | crown + GPS | 515 | 53 | 66% | - | 398 | 1.22 m | 26% | 2.30 m / 58% |
    | **SIFT 900 nm** | 952 | 316 | 62% | 20% | 453 | 0.76 m | 13% | 0.95 m / 15% |
    | SIFT D5 | 707 | 138 | 66% | 42% | 350 | 1.06 m | 21% | 1.08 m / 18% |
    | SIFT F5 | 687 | 115 | 67% | 40% | 345 | 1.06 m | 21% | 1.13 m / 18% |
    | SIFT E | 748 | 278 | 66% | 34% | 380 | 1.05 m | 19% | 1.32 m / 28% |
    | ORB E | 858 | 386 | 64% | 27% | 407 | 0.88 m | 15% | 1.11 m / 23% |
    | ORB 900 nm | 1037 | 499 | 59% | 13% | 498 | 0.72 m | 10% | 0.93 m / 15% |

  - **Findings: one trade-off.**
    - Runs that register many pairs (SIFT D5 / F5 / E) link more across passes but make more contradictory links.
    - Runs that register few (900 nm, SIFT or ORB) lean on the GPS-window fallback. Their links are cleaner, but they
      leave more trees split across passes.
    - SIFT E sits with the five-band runs and is slightly worse across passes (28% of pass pairs > 2 m apart). ORB E
      is in between.
    - ORB 900 nm has the cleanest numbers only because it links least (499 duplicates, 59% linked, 1037 IDs).
  - **SIFT 900 nm remains the best balance** (superseded the same day: see "Which ID run is best"). Neither detector nor input fixes cross-line parallax, so the linking
    change (consecutive first, then track-level cross-line links) is the next step.
  - Visual check, SIFT E: test frames 0016 / 0137 (another pass) share IDs 62, 66, 67 and 70 in the same
    arrangement; plausible, not verified.
  - Onboard: ORB is the detector NVIDIA VPI runs on the GPU, but on these frames it registers fewer pairs than SIFT.
- **Which ID run is best (discussion 2026-11-21; the user withdrew the visual "900 nm looks best").** Answer: **SIFT
  on five bands, F5 (D5 is a near tie)**; superseded on 2026-11-22 by XFeat on frame E's channels (XF-E3, see "XFeat
  on frame E"). Checks were scratch scripts (not kept), all label-free, on each run's own
  final outlines.
  - **Real crowns are never < 2 m apart:** within one frame the nearest other crown centroid is median 5.6 m, 5th
    percentile 3.8 m, 0 of 2559 crowns < 2 m. So two IDs < 1.5-2 m apart on the map are the same tree split in two.
  - **Two error types, each run's rate:**
    - Wrong merges = cross-line same-ID crown pairs whose outlines do not overlap.
    - Splits = share of IDs with another ID < 1.5 m away.

    | Run | IDs | Wrong merges, cross-line | Wrong merges, within-line | Split IDs (twin < 1.5 m) | IDs after merging twins < 2 m |
    |---|---|---|---|---|---|
    | crown + GPS | 515 | 22% | 2.3% | 5% | 479 |
    | SIFT 900 nm | 952 | 8.9% | 2.8% | 48% | 530 |
    | SIFT D5 | 707 | 9.6% | 3.5% | 36% | 480 |
    | **SIFT F5** | 687 | 9.3% | 3.1% | 37% | 473 |
    | SIFT E | 748 | 12.4% | 4.0% | 40% | 491 |
    | ORB E | 858 | 11.1% | 2.6% | 45% | 499 |
    | ORB 900 nm | 1037 | 8.2% | 2.7% | 48% | 560 |

  - **Why F5 / D5:**
    - Same cross-line wrong-merge rate as the 900 nm runs (9.3-9.6% vs 8.2-8.9%), but far fewer split trees (36-37%
      vs 48% of IDs; 687-707 vs 952-1037 IDs).
    - Crown + GPS splits least but makes 2.4x the wrong merges. Splits can be fixed afterwards by merging IDs < 2 m
      apart, which is safe given the crown spacing. Wrong merges (two trees under one ID, mixing their NDVI / PRI)
      cannot be fixed afterwards.
    - SIFT E and ORB E are worse than F5 on both errors.
  - **Why 900 nm looked best before:** spread, > 3 m outliers and "links refused" penalise runs that link more.
    - Spread grows with the sightings per ID. Matched by track length the gap mostly closes (median spread, 900 nm vs
      F5: 2 sightings 0.63 / 0.63 m, 3-5 sightings 0.66 / 0.83 m, 6+ sightings 1.39 / 1.49 m; > 3 m outliers at 6+
      49% / 48%).
    - Refused links are candidates that were not used.
    - On the overlays the 900 nm IDs look consistent because they are short tracks; the same tree carries another ID
      on the next pass.
  - **Caveats:**
    - Label-free only. A whole capture misregistered by one crown spacing makes consistent wrong links that these
      checks miss. Validate on hand-linked sequences.
    - Within-line wrong merges are low for every run (2-4%), so the runs differ across passes.
    - Each ground point is seen in ~9 captures (142 footprints x ~800 m2 over a ~12,300 m2 union), but IDs average
      2.7-5.0 sightings. Even after merging twins < 2 m, 470-560 IDs remain, so trees are still split by more than 2 m
      across passes.
    - A rough count from crown density (1.74 per 100 m2 in frame centres x the union) gives ~210-250 trees. It is
      uncertain because detections vary from frame to frame.
  - **Next:**
    - Five-band SIFT (F5 or D5) for registration.
    - A final merge of IDs < 2 m apart.
    - The linking change (consecutive first, then track-level cross-line links) to reduce splits further.
    - Onboard, five-band SIFT is too slow on the Orin CPU, so cross-line linking belongs in the back-end or after the
      flight.
- **Per-crown feature matching with pixel geo-positions (discussion 2026-11-21, user's idea; scratch tests, not kept).**
  - **The idea:**
    - Every pixel inside a crown polygon has a ground position from the camera model.
    - Match SIFT / ORB keypoints inside each crown polygon, and accept a match only near the position the pixel's
      geo-position predicts, within that position's uncertainty.
    - This is crown-level guided matching. Each crown gets its own evidence instead of one rigid transform per
      capture pair, so it tolerates parallax between trees of different height.
  - **Pixel geo-position errors are not independent per pixel.**
    - All pixels of a capture share its pose error: GPS ~1.5 m between consecutive captures, 2-3 m or more between
      passes, plus yaw.
    - Each tree adds relief displacement r x dh / H (up to ~2 m).
    - So the "confidence" is a gate (the pose covariance plus a relief term), not evidence that tells neighbours 4-6 m
      apart from each other. Relative positions within one capture are accurate; absolute ones are not.
  - **Test 1:** ratio-test matches vs the GPS + heading prediction, 20 consecutive and 36 cross-line pairs (30 from
    the sift_test sample + the 6 test-frame pairs). Values: matches within 4 m of the prediction (chance), then crowns
    with >= 3 matches inside the crown that land in one crown of the other capture.

    | Input | Consecutive: within 4 m | Consecutive: crowns with evidence | Cross-line: within 4 m | Cross-line: crowns with evidence |
    |---|---|---|---|---|
    | SIFT 900 nm | 72% (9%) | 33% | 8% (5%) | 2% |
    | ORB on E3 | 70% (11%) | 41% | 11% (8%) | 2% |
    | SIFT E3 | 74% (9%) | 59% | 13% (6%) | 4% |
    | SIFT D5 | 77% (9%) | 65% | 12% (7%) | 8% |

  - **Test 2, cross-line with an unknown pass offset:** each pair takes its best 2 m-radius cluster of residual vectors
    within 10 m, compared with randomly re-paired matches.
    - Clusters reach >= 2x chance in 28% (900 nm), 36% (E3) and 44% (D5) of pairs; the median pair is at chance.
    - At that offset, 13% / 25% / 30% of crowns get >= 3 agreeing matches. Part of this is chance, because the offset
      was chosen to maximise the count.
  - **Conclusion:**
    - Within a line, per-crown guided matching works, and multi-band input matters: crowns with direct evidence go
      from 33% (900 nm) to 59% (E3) and 65% (D5); ORB on E3 gets 41%.
    - Within-line linking already has only 2-4% wrong merges, so the gain there is coverage of the pairs global RANSAC
      missed, plus parallax tolerance.
    - Across passes (the real problem), crown appearance changes too much for SIFT / ORB to supply per-crown
      evidence. The passes are 15-25 m apart at H ~38 m (~20-35 deg view change, the other side of each 3D crown
      visible), so most cross-line matches are random.
  - **Other methods proposed, in order:**
    1. **An evaluation set first:** hand-link the same trees in ~6-10 capture pairs (within-line and cross-line), or
       use an SfM reference (2). Without one, label-free proxies keep misleading.
    2. **Offline SfM** (OpenDroneMap / COLMAP / Pix4D, as was done for 0010 / 0011) on all 142 captures of 0012SET:
       accurate poses + a canopy surface model, so crowns can be orthorectified and parallax removed. That gives
       reference IDs, tree heights, and an upper bound for the online method.
    3. **Track-level cross-line association:**
       - Build reliable within-line tracks first.
       - Align whole passes to each other with the constellation of many tree positions (RANSAC / ICP on 30-60 trees,
         sizes as weights), not one capture pair's ~5 shared crowns. The pattern is far more distinctive with more
         trees.
       - Then assign trees (Hungarian / global assignment, one crown per capture per ID), and merge IDs < 2 m apart.
    4. **Relief correction:** a tree height per track from its within-line parallax (seen in ~4 consecutive captures),
       so corrected positions agree across passes.
    5. **Learned wide-baseline matchers** (SuperPoint + LightGlue, LoFTR / RoMa) on the 6 test cross-line pairs:
       much more robust to viewpoint change than SIFT / ORB. GPU; offline first, Jetson cost to be measured.
    6. **Better GNSS** (RTK / PPK): cm-level poses would make cross-pass linking mostly geometric (with relief
       correction). It is a hardware / operations change.
    7. **ID management:**
       - Operating threshold ~0.6-0.7, so the same crowns are detected in every frame.
       - Edge-cut crowns attach to IDs but never start one; a tentative ID needs >= 2 sightings.
       - A global, not greedy, clustering of links.
  - **Onboard split:**
    - The front-end does within-line linking with per-crown guided matching on E3 (already computed for R2b; ORB on
      the GPU via VPI, or reduced SIFT) plus the GPS-window IoU fallback.
    - The map back-end or post-flight does the cross-line work (3-5).
- **XFeat (https://github.com/verlab/accelerated_features; discussion 2026-11-21, nothing installed or run).**
  - **What it is, from the README:**
    - A lightweight CNN (CVPR 2024) giving a keypoint heatmap, a 64-D dense descriptor map and a reliability map.
    - Sparse or semi-dense matching (semi-dense refines matches with coarse local descriptors), plus an optional
      learned matcher LighterGlue (~3x faster than LightGlue, trained on XFeat features).
    - Trained on MegaDepth + a 20k COCO subset.
    - Speed: real-time sparse on a laptop i5 CPU at VGA; >150 FPS single-batch on a GPU at VGA; ~1400 FPS on an
      RTX 4090. It mentions Jetson deployment but gives no Jetson numbers.
    - No ONNX / TensorRT export. Apache-2.0. Usage via torch.hub, `detectAndCompute(..., top_k=4096)`.
    - Claimed far more robust than SIFT / ORB to viewpoint and illumination change. The README gives no SIFT / ORB
      numbers; MegaDepth-1500 AUC@5/10/20 is 0.564 / 0.710 / 0.819 for XFeat + LighterGlue against 0.591 / 0.738 /
      0.841 for SuperPoint + LightGlue (1024 px, 4096 keypoints).
  - **Confirmed from the code on 2026-11-22:**
    - The network averages input channels to grey, then instance-normalises.
    - It is not rotation invariant (an image turned by 90 deg gives chance-level inliers).
    - The matching functions are `match_xfeat` / `match_xfeat_star` (mutual nearest neighbours; `match()` defaults to
      cosine 0.82); `match_lighterglue` needs kornia.
  - **Where it could help:**
    - **Onboard within-line registration (most likely gain):** at roughly SIFT-like quality, it is cheap enough for the
      Orin (GPU, or CPU while the GPU detects). Five-band SIFT is not (~0.5-2 s per capture). That makes per-crown
      guided matching (59-65% of crowns with direct evidence with SIFT on E3 / D5) affordable in the front-end.
    - **Cross-pass linking (the real problem; uncertain):**
      - SIFT / ORB give near-chance matches across passes.
      - Learned descriptors trained for wide baselines, and especially LighterGlue's context-aware matching (better
        than a ratio test on repetitive texture), may lift that.
      - But canopy texture is far from MegaDepth, and across passes the other side of each 3D crown is visible.
        Matching cannot remove the parallax, so track-level association / SfM / RTK are still needed.
  - **Points to handle:**
    - Reversed headings across passes: de-rotate capture b to a's heading (known from yaw) before matching, since
      XFeat is likely not rotation invariant.
    - Multispectral input: run per band and pool with de-duplication, as D5 / E3, or feed 900 nm / E as grey.
    - 1255x922 is ~2.5x VGA.
  - **Test plan (done 2026-11-22, see "XFeat on frame E"):**
    - Add an `XF-<input>` (+ LighterGlue) kind to `sift_common.Features`, with heading de-rotation.
    - Run `sift_registration_test.py` and the per-crown gate test. The cross-line gate test (Test 1 / Test 2 above)
      decides; consecutive acceptance is secondary.
    - Time it on the desktop, then on the Orin.
    - Adopt for the onboard front-end if within-line evidence matches SIFT E3 at a fraction of the cost. Adopt for
      cross-line only if per-crown evidence rises well above the 2-8% of SIFT / ORB.
- **XFeat on frame E (2026-11-22, user's request; `geotransform/geo_tran_xfeat_E/`, its `README.md` has the
  tables).**
  - **Setup:**
    - XFeat kinds in `sift_common.Features`:
      - `XF-E`: frame E as grey (= what XFeat does with colour);
      - `XF-E3`: each channel separately, pooled with de-duplication;
      - `XFS-E`: semi-dense XFeat*;
      - `XFLG-E`: LighterGlue.
    - Capture b is turned by quarter turns to a's heading (from GPS + yaw). The chosen turn was the best one on every
      turn pair that registers.
    - Runners: `run_xfeat_tests.sh` and `run_xfeat_ids.sh` in the folder.
  - **Registration test** (`registration_test/`; same pairs as `sift_test/`), consecutive (median inliers) / turns /
    cross-line sample / test-frame cross-line:
    - XF-E 103/131 (111) / 3 / 18/120 / 0/6.
    - **XF-E3 104/131 (293) / 4 / 24/120 / 0/6.**
    - XFS-E 103 (78) / 3 / 11 / 0.
    - XFLG-E 101 (217) / 4 / 15 / 0.
    - For comparison, SIFT E3 gave 100 (45) / 3 / 11 / 0 and D5 107 (96) / 4 / 16 / 0.
  - **Per-crown test with chance** (`gate_test/gate_test.md`, `scripts/feature_gate_test.py`):
    - **The evidence count needed a chance baseline,** since XFeat returns 3-8x more matches. Without it XF-E3
      looked like 51% of crowns with cross-line evidence; that equals its chance level (58%).
    - **Cross-line, at each pair's best offset, excess over chance:** XF-E +33 points (46% vs 13%), XFS +28,
      LighterGlue +23, SIFT E3 +22, D5 +21, XF-E3 +19.
    - **Within a line, matches within 4 m of the prediction:** LighterGlue 89%, D5 77%, E3 74%, XF 63-64%, XFS 60%.
    - **LighterGlue across passes** returns very few matches (it mostly declines).
  - **Timing:**
    - Features / matching per pair: on the RTX 4070 XF 38-46 / 6-18 ms, LighterGlue 40 ms matching. On the desktop
      CPU XF-E 182 / 101 ms, XFS 178 / 142, XFLG 181 / 1220, SIFT E3 287 / 445.
    - A warm plain XF-E extraction is ~5 ms per image.
    - The Orin is not measured. From the Mask R-CNN ratio (~7-8x), expect very roughly tens of ms per image on its
      GPU.
  - **ID runs (scored in `geotransform/comparison.md`, errors table):**
    - XF-E (`ids_grey/`): 633 IDs, wrong merges 14.3% cross / 3.0% within, split IDs 31%, 464 after merging twins.
    - **XF-E3 (`ids_channels/`, + videos; `ids_grey/` has videos too): 622 IDs, 9.7% / 2.5%, split IDs 25%, 456 after merging; registered
      cross-line pairs 201/450 (F5 159, D5 172).**
    - So XF-E3 is the new best balance on the label-free checks. It matches five-band SIFT's wrong-merge rate and
      splits fewer trees, from frame E alone (already computed onboard), at GPU speed.
    - Spread and outliers are slightly higher, but those grow with track length (4.1 vs 3.7 sightings per ID).
  - **Visual check:** test frames 0016 / 0137 share 8 IDs (49, 52, 55, 57, 58, 61, 62, 65; SIFT E 4), arranged
    consistently with the ~30 deg heading change.
  - **Still open:**
    - Every run splits trees across passes (456-560 after merging twins).
    - The 6 test-frame cross-line pairs are never registered directly.
    - The linking change (consecutive tracks, then track-level cross-line links) and hand-linked validation remain
      the next steps.
    - Measure XFeat on the Orin. Done 2026-11-24: 118 ms for E3 extraction, 74 ms matching per pair; see "Online
      mapper on the Orin Nano".
- **Videos of every crown-ID folder (2026-11-21, user's request; `geotransform/make_videos.sh` runs
  `scripts/geotransform_videos.py` on each `geotransform/geo_tran_*/`)**: `<folder>/videos/`, log `<folder>/videos.log`.
  - Speed: 1 capture per second (1 s each, 2x real time), encoded at 10 fps.
    - The user first chose 2 captures per second for SIFT 900 nm, then asked for 1.
    - A 10-captures-per-second overlays video was made and then deleted at the user's request.
  - `overlays.mp4`: 1256x922, 142 s.
  - `map.mp4`: ~1254x922, 145 s.
    - A tree appears at its final `trees.csv` position when first seen.
    - Its colour is the number of captures it has been identified in so far: discrete viridis, 1 to that run's most
      sightings (21 for the 900 nm runs, 25-26 for the others), so the scales differ slightly between runs.
    - The dotted red box is the current capture's footprint, and that capture's IDs are labelled.
    - The last frame has no box and is held 2 s.
  - `side_by_side.mp4`: ~2516x922, 145 s; the left panel holds the last overlay under the final map.
- **Onboard cost of SIFT (discussion 2026-11-20):** the offline test's ~30 min is not the per-capture cost.
  - Why it is long: 5 inputs incl. five-band ones, ~270 pairs per input both ways, float stacks recomputed from raw,
    8000 features at contrast threshold 0.02.
  - Live, per capture: features once on one band, matched to the previous 1-2 captures.
  - Still likely too slow on the Orin Nano's CPU (desktop: a few tenths of a second; the Orin CPU is ~3-5x slower)
    against ~0.5 s spare per capture.
  - Options:
    - fewer features (1-2k), half resolution, only the predicted overlap region;
    - run on the CPU while the GPU detects;
    - GPU features (NVIDIA VPI: ORB / optical flow);
    - cross-line linking in the separate map process (can lag or run post-flight).
  - These flights captured every 2.0 s (median), not 1 s. Measure per-capture time on the desktop, then the Jetson,
    before adopting.
- **Next steps for reliable IDs:**
  1. Done (2026-11-20 / 21): registration on interior crowns with a GPS prior and forward-backward checks; registration
     inputs tested (E570, E3, 900 nm, five bands, float stack; SIFT and ORB).
  2. Link consecutive pairs first and fix those tracks; then cross-line links only between whole tracks, with several
     sightings agreeing and a confident line offset.
  3. Validate on a few hand-linked sequences.
- Scratch diagnostics for this section (`geo_explore.py`, `axis_check.py`, `iou_check.py`, `xline_diag.py`,
  `sift_check.py`) were in the session scratchpad and are not kept.

### Online tree map: SLAM-style design and runtime (discussion 2026-11-23; prototype: next section)

- **Is it SLAM?** Yes, GNSS-aided 2D landmark SLAM (factor graph).
  - Unknowns: per capture a pose (E, N, yaw, scale); per tree a position (E, N); later global mount yaw offset, GPS
    lag, canopy height.
  - Factors: a GPS prior per capture (the GPS tags are fitted as variables, sigma ~2 m), a yaw prior (DLS yaw + mount
    offset), a relative pose per registered capture pair (XFeat + RANSAC similarity), crown observations. Revisits
    from other passes are loop closures.
  - GPS anchors the map, so there is no drift or scale ambiguity; the map is 2D on the canopy plane.
- **Processes:** front-end (GPU: R2b + XFeat on frame E; CPU: radiometry, cleaning, NDVI / PRI) and mapper (CPU:
  partners by footprint overlap, association, sliding-window solve, outline fusion, health, map publishing). Separate
  processes because of Python's GIL; all GPU work in one process (one CUDA context).
- **Edge crowns:** XFeat tie points fix the poses, so cut crowns do not bias them. Edge sightings join association
  and the outline vote, not the position. Per-tree vote grid in map coordinates: cells inside a frame vote in / out,
  cells outside it do not vote, so cut crowns do not shrink the fused outline; position = its centroid; trees only
  ever seen cut are flagged partial.
- **Solve time** (scratch `gn_bench.py`, not kept; synthetic, Gauss-Newton + sparse solve + Huber, Python, desktop
  i5-10600K): window of 10-40 captures 17-28 ms; whole flight (142 captures, ~690 trees, ~1950 unknowns) 106-149 ms.
  Expect 3-5x on the Orin CPU. The synthetic data assume correct associations (pose error relative to the map
  0.04-0.09 m, trees 0.17-0.25 m); real limits are wrong links and parallax.
- **Per-capture budget on the Orin (15 W, 300 proposals):** measured pipeline 477 ms (detection 354) + XFeat
  (unmeasured on the Orin) ~40 ms features grey / ~120 ms three channels and ~30-80 ms matching two consecutive
  partners -> ~0.6-0.75 s. Cross-line partners (~60-160 ms) wait for idle GPU time. Mapper ~0.1-0.2 s per capture in
  parallel. Measure XFeat on the Orin first.
  - Measured 2026-11-24: front-end 0.96 s per mapped capture. Consecutive registrations took 303 ms, not 30-80,
    because CPU RANSAC is 82 ms per pair. Cross-line pairs cost 134-165 ms each. See "Online mapper on the Orin Nano".
- **Overlap of flight 0012 (flown manually):** consecutive footprints (33.1 x 24.3 m) overlap a median 69% (p10 64%;
  1 of 141 pairs < 50%). Time step median 1.0 s (p90 3 s, max 17 s). Heading changes > 30 deg in 10 pairs (> 90 deg
  in 5). Each capture overlaps a median 8 earlier non-consecutive captures by >= 30% (p90 18). So consecutive overlap
  suffices; choose partners by footprint overlap, not by flight line.
- **`gp_262_20230809_lidar_ms_veg_ref.laz`** (repo root, added 2026-11-23; the user asked whether it is better data;
  scratch `laz_inspect.py`, not kept):
  - What it is: one fused point cloud. LAS 1.2, point format 3, 12.05 M points (~1500 / m2), NAD83(2011) / UTM 11N
    (~55.6 N, ~119.5 W), irregular plot inside a 93 x 85 m box.
  - Attributes: classes 1 / 2 (ground), RGB, extra float bands `ms_blue / ms_green / ms_red / ms_rededge / ms_nearir`,
    and `veg_ref` (description "seg_pred") with only 2 values (vegetation vs ground), not tree instances.
  - Scene: young trees / shrubs, height p99 4.2 m, max 9.3 m; 20% of 0.25 m cells > 2 m, 0.5% > 5 m.
  - Band values look inconsistent: median red edge 0.30 > NIR 0.14 (vegetation is brightest in NIR).
  - **Not a replacement:** no raw frames, per-capture GPS / attitude or capture sequence (it cannot exercise
    segmentation, XFeat matching or the pose fit); no 528 / 570 nm (no PRI); no tree labels; different forest type.
  - Possible uses: a simulator (virtual nadir frames along a planned path with known poses and simulated GPS noise;
    2.5D, so no parallax) or a CHM tree-detection example.

### Online tree mapper prototype: `online_mapper/` (2026-11-23, user's request; run on the Orin 2026-11-24, see "Online mapper on the Orin Nano")

A self-contained package (`online_mapper.tar.gz`, 1.32 GB) that replays flight 0012SET's raw captures at their
recorded intervals through the design above. Plan and status: `online_mapper/PLAN.md`; Orin steps:
`online_mapper/README.md`.

- **Build.** `scripts/make_online_mapper.py` fills `online_mapper/data/` (hard links) and writes the tarball:
  - R2b E from `jetson_bench_e/models/r2`; `maps.npz` / `meta.json` from `jetson_bench_e`;
  - `camera.json` from the crown-and-GPS calibration;
  - 142 captures x 4 raw TIFFs (`_1 _2 _3 _5`);
  - reference crowns from `geotransform/r2be_detections`;
  - offline metrics; the desktop run's summary.
- **Code.** Python package `online_mapper/treemap/`; run from `online_mapper/` with `python -m treemap replay |
  evaluate | remap`.
  - Only the Orin venv's packages: own UTM (within 0.2 mm of pyproj), raster polygon overlaps, numpy Gauss-Newton
    with `np.bincount` normal equations; no scipy / shapely / pyproj / exiftool.
  - XFeat inference code + weights vendored in `treemap/xfeat/` (Apache-2.0).
  - `run_orin.sh <name> [settings]` adds tegrastats.
- **Processes.**
  - Replay thread.
  - Front-end (main process, GPU): TIFF tags parsed directly -> running-DLS reflectance -> remap -> frame E -> R2b
    (300 proposals, 0.75) -> `clean_masks` -> per-crown NDVI / PRI + outline -> XFeat E3 (8000 keypoints, batch of 3)
    -> registration to the previous 1-2 captures (footprint overlap >= 30%). Up to 4 cross-line partners are
    registered when the GPU is idle.
  - Mapper (spawned process, CPU, 2 BLAS threads): factor graph over capture poses (E, N, psi, s) and tree positions,
    with GPS prior / GPS step / heading / scale priors, 4 tie points per accepted registration, and crown observations
    (interior crowns only).
- **Online map updates.**
  - Sliding window of 20 captures, 3 Gauss-Newton iterations.
  - Lines split by > 30 deg heading change or > 6 s gap: 14 lines.
  - Cross-line registrations accepted per pair of lines when the largest cluster of agreeing offsets (1.5 m) holds
    >= 3 and >= half of them; then a full solve and tree merges. Duplicates < 1.5 m with no shared capture are merged.
  - End of flight: full adjustment, fused outlines (vote grid; cells outside a frame do not vote), outputs in the
    `geo_tran_*` column format.
  - `remap` reruns only the mapper on the saved front-end messages (`messages.pkl`).
- **Desktop real-time replay** (`online_mapper/results/desktop_rt_final/`, also in `data/reference/desktop_rtx4070/`):
  - Timing: front-end 203 ms per capture (detection 47, XFeat 16, matching + RANSAC for 2 partners 70); mapper 16 ms
    (cross-line steps up to ~0.5 s); latency median 235 ms, max 724 ms; no backlog.
  - Crowns: F1 0.994 vs the offline detector.
  - Map: 583 IDs; wrong merges 8.9% cross-line / 4.9% within-line; split IDs 7%; 499 IDs after merging < 2 m.
    Offline XF-E3: 622 / 9.6% / 2.5% / 25% / 456.
  - Capture corrections: median 3.5 m (p90 7.8 m). Online tree positions within 0.34 m (p90 1.8 m) of the final
    adjustment.
- **Findings on the way.**
  - GPS tags carry along-track error. The camera's SubSecTime is constant (`.7997...`), so capture times have 1 s
    resolution and two captures can share a second. At ~7 m/s the corrections were along 2.5 m vs cross 1.6 m
    (median), with 7-19 m spikes on stale fixes. Hence the anisotropic GPS sigmas (1.5 m cross / 4 m along; steps
    0.7 / 3 m). Superseded 2026-11-24: the sensor's millisecond clock + a solved GPS lag, along = cross (see
    "Capture timing and a GPS lag").
  - XFeat top-k 4096 failed the forward-backward check on ~half of the good consecutive pairs; 8000 as offline.
  - Per-pair registration scale is unbiased (median 0.994) but scatters +-4% (parallax / tilt). Hence tie sigma
    0.4 m.
  - The mapper's BLAS threads competing with the front-end made window solves 100-490 ms instead of 4-7 ms.
  - Trees seen only cut at the frame edge kept stale positions until refreshed after each window solve.
  - A median-based cross-line rule accepted 5-of-20 clusters and contradictory offsets for one pair of lines; hence
    the largest-cluster + majority rule.
- **Label-free checks cannot rank mapper variants.** GPS / tie sigmas and cross-line rules move them by 1-2 points.
  With no cross-line links at all, 7.4% of cross-pass same-ID pairs still fail the overlap test (pass misalignment
  counts too). The end-of-flight outline merge (`--merge-outline-iou`, off) trades IDs for wrong merges (0.5: 568 IDs,
  9.3%; 0.3: 504, 10.4%). Hand-linked sequences are needed.
- **Next.**
  - The user runs `bash run_orin.sh orin_rt` (and `--speed 0`) on the Orin and sends back `results/`. Done
    2026-11-24 with the final code (0012, 0012 with 2 partners, 0011): see "Online mapper on the Orin Nano".
  - Then: hand-linked validation; online estimation of the yaw offset / canopy height / GPS lag.
- **Live videos and flights 0010 / 0011 (2026-11-23, user's request).**
  - `python -m treemap video <run>` (`treemap/video.py`) reads the run's `history.pkl` (the map after every capture,
    recorded by the mapper; `history=True`) and `frames/`. It writes `video/live_mapping.mp4`:
    - left: the capture with its crowns and tree IDs;
    - right: the map as it stood after that capture, each tree drawn with the outline of its most central sighting;
      fitted path, current footprint in red, the capture's trees outlined in black;
    - colour in both panels: captures detected in so far (discrete viridis, 1 .. 12+). Health is not shown;
    - a final map with fused outlines, held 3 s. Also `map_final_detections.png` and `closure_<capture>.png`.
    - One capture per second; ~30 s to render on the desktop.
  - **Loop closures** (user's question: not at every line change).
    - Checked at every line end, every 10 captures and at the end of the flight. A closure needs >= 3 agreeing
      cross-line registrations that are also >= half of that pair of lines' registrations.
    - Correction (2026-11-24, scratch `closure_diag.py`): in the real-time replays every cross-line registration of a
      line arrives before its line-end check (the GPU is idle most of each interval), so timing is not what blocks
      closures. Lines without a closure at their end either had nothing to close (no registration to an earlier
      line: 0010 5 of 8 lines, 0011 6 of 32, 0012 6 of 21, Chile 4 of 27; first passes, transit), were already
      closed by a periodic check during the line (long revisiting passes), or had registrations that failed the
      agreement rule (0010 2, 0011 13, 0012 6, Chile 5; mostly short turn lines with 1-4 registrations).
    - Logged in `calibration.json` `loop_closures`: trigger, pairs of lines, agreeing / total, offset, trees merged,
      capture shift. The video shows a magenta banner for 3 captures and links the capture pairs.
    - 0012: 13 closures (7 at line ends, 5 periodic, 1 final); line ends 0-4 and 7 made none.
  - **Per-flight data:** `data/flight_<F>/` holds maps.npz, meta.json, camera.json and reference/; replay with
    `--flight 0011SET`. Extra tarball `online_mapper_flights_0010_0011.tar.gz` (2.1 GB).
  - **Calibration, 0010 / 0011.** R2b E crowns on every capture: `geotransform/r2be_detections_{0010,0011}SET`. Then
    `geotransform_track.py` -> `geotransform/calib_*`.
    - 0011: 128 pairs, yaw offset -6.6 deg, 2.75 cm/px, H 39.3 m, canopy plane 237.81 m.
    - 0010: only 12 pairs (40 captures over 80 s): -4.25 deg, 50.8 m, canopy plane 227.6 m, inconsistent with 0011
      over the same area, so 0010 uses 0011's calibration.
    - `geotransform_track.py` crashed on 0011 after the calibration: `buffer(0)` gave a MultiPolygon. Fixed (largest
      part kept). `calib_0011SET/calibration.json` was written from the log's calibration line; the rest of that
      folder is from the crashed run.
  - **Real-time replays** (`online_mapper/results/live_{0010,0011,0012}SET/`; 0012 = remap of `desktop_rt_final` with
    history):

    | Flight | Captures / lines | Crowns F1 vs offline | Tree IDs | Wrong merges cross / within | Split IDs | Closures | Front-end ms (p90) |
    |---|---|---|---|---|---|---|---|
    | 0010 | 40 / 6 | 0.992 | 166 | 8.8% / 2.3% | 6% | 3 | 219 (296) |
    | 0011 | 242 / 10 | 0.994 | 752 | 11.5% / 2.1% | 5% | 15 | 220 (465) |
    | 0012 | 142 / 14 | 0.994 | 583 | 8.9% / 4.9% | 7% | 13 | 203 (220) |

    - R2b was trained on frames of 0010 / 0011, so their crowns are partly in-sample.
    - The videos show the main weakness: a line that revisits a mapped area starts new IDs, and they join the
      earlier trees only when the next closure is accepted.
  - **Method name** (user, 2026-11-23): the user suggested "Live S Tree Mapping (LSTM)". Claude flagged the clash
    with LSTM networks and proposed TRAIL (Tree Recognition And Incremental Live mapping). Not decided.
- **Overlapping trees removed (user's request, 2026-11-23; `dedup_iou`, default 0.3).**
  - At every loop closure (outline of each tree's most central sighting) and at the end (fused outlines, repeated
    with re-solves until none are left), tree pairs with IoU >= 0.3 cannot both exist. The higher-confidence tree
    stays; confidence = sum of detector scores over its sightings.
  - Never seen in the same capture: merged (sightings kept). Detected side by side in one capture: the other tree is
    dropped and its crowns go to `suppressed_crowns.csv` (the user asked to keep only the most confident).
  - Without removal, overlapping pairs (IoU >= 0.3, fused outlines): 0012 105 (28% of trees), 0011 255 (46%).
  - With removal (`online_mapper/results/map_{0010,0011,0012}SET/`, remaps of the real-time runs; videos in
    `video/`):

    | Flight | Trees | Dropped | Overlapping pairs | Wrong merges cross / within | Split IDs |
    |---|---|---|---|---|---|
    | 0010 | 166 -> 140 | 4 | 0 | 9.3% / 1.5% | 1% |
    | 0011 | 752 -> 529 | 72 | 0 | 15.4% / 2.4% | 5% |
    | 0012 | 583 -> 465 | 30 | 0 | 11.6% / 5.2% | 3% |

  - The cross-line wrong-merge proxy rises (more cross-pass same-ID pairs, pass misalignment counts).
  - The video banner reports each closure's overlap merges / drops.
- **Comparison with the Pix4D orthomosaic (2026-11-23, user's request; 0010 / 0011 only, no mosaic of 0012).**
  Outputs in `online_mapper/results/mosaic_compare/<flight>/`.
  - **Mosaic crowns:** `scripts/mosaic_crowns.py`.
    - The Pix4D bands (file 1-5 = 570, 528, 645, 680, 900 nm: alphabetical band names, "Center 570" has a space) are
      rendered like frame E: bare-ground white balance (NDVI < 0.1), white point 1.4922, sRGB. `--match-frames=0011SET`
      sets per-band gains so the brightness matches that flight's frames E (otherwise ~165 vs ~90 mean level).
    - R2b on 49 frame-sized tiles (300 px overlap, crowns owned by tile cores): 183 crowns (159 not cut) at 0.75; 219
      at 0.5. Output: `mosaic/r2be_crowns_matched/`.
    - The user asked for more proposals: 1000 vs 3000 proposals and 100 vs 300 detections per tile give the same 183
      crowns (at most 27 raw detections in a tile). Misses are in the darker central band: low scores, not caps.
  - **`scripts/compare_mosaic.py`:** our mosaics, tree-level matching and overlays.
    - Mosaics from fitted vs GPS poses: fitted sharper in every flight (0010 +11%, 0011 +21%, 0012 +22%).
    - Tree level (common area): our trees match mosaic crowns at chance level, 9-13% within 1.5 m vs 8-9% for random
      points.
    - Our maps have ~2-3x more trees than R2b finds on the mosaic (0011: 456 vs 136 in the common area; the reference
      misses ~half).
  - **`scripts/register_to_mosaic.py`:** XFeat registration of each frame against the view rendered from the mosaic
    at the GPS pose -> Pix4D-based reference poses (0011: 130 of 242 registered, median 170 inliers; 0010: 18 of 40).

    | vs Pix4D reference pose (0011 / 0010) | GPS pose | Fitted pose |
    |---|---|---|
    | Position, median, after removing the common shift (3-5 m) | 4.9 / 4.0 m | 3.6 / 3.1 m |
    | Heading, median absolute | 2.8 / 4.2 deg | 1.1 / 1.7 deg |
    | Scale ratio | 1.12 / 1.12 | 0.98 / 1.08 |

  - **Check of the method:** crowns projected with the reference poses land within 1.5 m of a mosaic crown 44% of
    the time (about the ceiling, given the reference's recall); fitted poses 9% (18% after the common shift), GPS
    12% (11%).
  - **Conclusion:** detector and evaluation are sound; the online poses are 3-5 m off relative to Pix4D, too coarse
    for crown-level positions. That is also why trees are split across passes.
    - The registration scale (0.896: camera ~35.7 m above the canopy, not 39.3 m) is not the fix alone. A remap of
      0011 with the canopy plane moved (241.9 m), with or without looser GPS sigmas, made pose errors worse (6.7 m).
    - Pix4D georeferences from the same GPS, so the gap is more likely the pass-to-pass tie-up than one calibration
      value.
    - Next ideas: per-line GPS bias variables, a free global scale, more / better cross-line ties, or localising
      against a prior orthomosaic.
  - **Where the error is (2026-11-23, user's question whether the relative positions are right).** Scratch scripts,
    not kept. Same 819 interior crowns of 89 well-registered 0011 captures, projected with fitted / GPS poses vs the
    Pix4D-registered poses; residual after the best correction of each kind (median, p90):

    | Correction allowed | GPS poses | Fitted poses |
    |---|---|---|
    | one shift, whole flight | 5.2 / 10.3 m | 4.7 / 11.8 m |
    | one similarity, whole flight | 5.2 / 10.6 m (scale 1.02, -0.6 deg) | 3.1 / 11.0 m (scale 1.08, -1.2 deg) |
    | one similarity per line | 3.6 / 9.0 m | 2.6 / 7.8 m |
    | one shift per capture | 1.1 / 2.1 m | 0.9 / 2.1 m |

    - Within a capture positions are right (0.9 m is about the comparison's own noise).
    - A global scale / rotation (fitted map 8% smaller, 1.2 deg rotated) explains part of the rest, but the passes are
      offset from each other by 1-9 m (per-line shifts) and deformed along each line.
    - Relative motion between consecutive captures of a line, vs Pix4D: fitted 1.1 m median (p90 5.3 m; 15% of a
      7.7 m step), GPS 1.7 m (p90 9.4 m).
    - Per-line scale vs Pix4D: fitted 1.03-1.23, GPS 1.01-1.21. Pix4D's map is larger than the GPS track too: one of
      the two is mis-scaled, and without ground control points it cannot be told which.
    - Relief: no systematic radial offset (-0.02 x distance). But the crown-to-mosaic distance grows from 0.8 m near
      nadir to 1.6 m at 15-25 m: tree-height variation shows as scatter at the frame edges. A uniform canopy height is
      absorbed by the scale.
  - **Public multispectral datasets** (user's request, web search + record pages read 2026-11-23):
    - **Best lead:** Zenodo 17115175, "Forest Multispectral Dataset at Different Light Environment Conditions" (CC BY 4.0).
      - MicaSense RedEdge (475 / 560 / 668 / 717 / 840 nm), nadir, on an octocopter.
      - Pinus insigne plantations in Chile: site 1 20 years old at 50-60 m, site 2 6 years old at 30-40 m; ~1 ha each.
      - Overlap >= 95% forward / >= 75% side, 3-5 m/s. Six surveys (morning / noon / afternoon); camera GPS 1-2 m.
      - One 38.3 GB zip. Not stated on the page: whether it holds raw IMG_xxxx_N.tif captures, autonomous vs manual,
        GCPs, labels.
    - msuav500k (Zenodo 16743975): processed, calibrated, aligned 512 x 512 patches. No usable flight sequences.
    - sample.micasense.com: single raw captures (70 / 80 / 120 m), not missions.
    - Raw-capture missions outside forest, possibly useful for testing the geometry:
      - MicaSense's RedEdge-MX sample flight: 80% overlap, 200 ft.
      - Vineyard Botrytis dataset (Data in Brief): 16,504 RedEdge 3 images with RTK-surveyed GCPs.
      - RedEdge-M blueberry orchard dataset: raw + orthomosaics.
      - Sequoia subtropical forest (Brazil): raw.
    - None has the 528 / 570 nm pair, so no PRI, and R2b would see a band shift.
- **External replay: Chile pine plantation, Zenodo 17115175, survey 2020_11_20_2 (2026-11-24, user's request; camera
  refit for this run only).** Outputs in `online_mapper/results/chile_20_2/`.
  - **Data.**
    - The zip's table of contents was read by HTTP range requests (scratch `http_zip.py`, not kept): 7 survey folders
      of raw captures + a panel CSV. Site at -35.2262 / -72.1586 = folders 20_1, 20_2, 23_1 (20-year-old pines,
      50-60 m); site at -35.2200 / -72.1566 = 21_1, 21_2, 22_1, 22_2 (6-year-old).
    - Only 2020_11_20_2 was downloaded (its contiguous byte range, 4.4 GiB, CRC-checked) to
      `../external_data/zenodo_17115175/extracted/MicaSense/2020_11_20_2/`: 500 captures, 335 at mission altitude.
    - Standard RedEdge: files _1-_5 = 475 / 560 / 668 / 840 / 717 nm. Full MicaSense XMP (lens model, DLS
      yaw / pitch / roll, irradiance, PressureAlt).
    - Same timestamp problem as our camera: SubSecTime constant (.4), captures exactly 1 s apart.
    - GPS speed 2.3-2.9 m/s; 54 m above take-off. Altitude swings +-8 m along lines, and the image scale follows it
      (correlation -0.85), so it is not terrain-following.
  - **Calibration:** `scripts/fit_external_flight.py` -> `chile_20_2/calib/` (meta.json, maps.npz, camera.json,
    fit.json, qa/, raw/ = gated hard links).
    - Lens + ECC band alignment: shifts at the centre 560 nm (-6.5, +11.2) px, 668 nm (-1.2, +2.2) px; crop 1245 x 926.
      The first greedy crop collapsed to 1 px (invalid pixels on every border line); replaced by the exact largest
      rectangle.
    - Input chosen with `scripts/external_input_test.py` (R2b crowns per frame >= 0.75, 8 captures): blue slot 475 nm
      bare 13.0 / match 14.1; 560 nm bare 15.2 / **match 16.6**. Hence roles 528 / 570 <- 560 nm, 645 <- 668, 900 <- 840
      and E brightness matched to 0011SET's frames E. No bare ground (median NDVI 0.9), so the bare-ground balance is
      unreliable here.
    - Heading offset -176 deg (camera mounted backwards relative to the DLS compass; GPS-track heading gives 179 deg).
    - **Scale is the hard part.** GPS step / image shift grows with the baseline: 3.4-3.7 cm/px at 1 capture, 4.1 at 3,
      4.6 at 6, also with matches restricted to crown interiors (so not a tree-top vs understory layer effect).
      - Calibrating on 3-6-capture baselines (4.84 cm/px) made the 1-2-capture tie chain ~35% longer than GPS.
      - Ratio on 1-2-capture baselines: 3.87 cm/px. Then x 0.924 (the first replay's median fitted scale): 3.57 cm/px,
        H 51.25 m, canopy plane 211.12 m.
      - The solver again settled ~8.5% lower (0.915), so the scale is not uniquely determined.
  - **Runs** (`--speed 1`, R2b on the external frames; label-free checks; no reference crowns):

    | Run | Consecutive / cross-line accepted | Trees (sightings) | Wrong merges cross / within | Split IDs | Correction median / p90 |
    |---|---|---|---|---|---|
    | `replay_scale_lag36` (4.84 cm, DLS) | 601 / 424 | 466 (9.1) | 28.4% / 2.0% | 5% | 16.8 / 41.9 m |
    | `replay_track_heading` (3.87 cm, GPS track) | 486 / 463 | 546 (7.9) | 14.3% / 2.4% | 2% | 6.1 / 14.3 m |
    | **`replay`** (3.57 cm, DLS) | 636 of 667 / 652 | 464 (9.4) | 18.2% / 1.3% | 0% | 8.0 / 17.8 m |

    - Final run: 18 lines, 31 loop closures (e.g. 37 of 37 registrations agree, passes 2.1 m apart); interior crowns
      linked to the previous capture 81%.
    - Online vs final tree positions 0.15 m; front-end 150 ms per capture, latency median 182 ms. Video and final map
      in `replay/video/`.
    - The GPS-track heading is too noisy at 1 s / ~2.5 m steps: 40 lines, fewer accepted registrations.
  - **Package changes (defaults unchanged; flight 0012 still reproduces, crowns F1 1.000):**
    - meta.json `band_roles` (which camera band fills each pipeline role) and `pri: false`;
    - `--heading dls|gps_track`;
    - `replay --calib DIR` (camera / tables apart from the raw captures).
    - Downloaded data was read with `python -I` through a launcher that puts only `online_mapper/` on `sys.path`.
- **Transect gate and tree confidence (2026-11-24, user's request; Chile 2020_11_20_2).**
  - Request: map only the parallel transects. Transit to the start, turns between passes (yawing) and the return home
    are localisation only (registered, in the pose graph, no detection). Heading from the DLS magnetometer yaw. Suggest
    ways to drop unconfident trees, and draw unconfident trees in light colours.
  - Outputs: `online_mapper/results/chile_20_2/replay_transects/` (the timed replay, confidence settings before
    tuning) and `transects/` (its `remap` with the final confidence settings, + `video/`; same map).
  - **Gate** (`--transect-gate true`, off by default; `FrontEnd.transect_check`, settings in `config.py`):
    - The DLS yaw (XMP `Camera:IrradianceYaw`, or `DLS:Yaw` in radians) must be within `transect_tol_deg` 25 of the
      transect bearing or its reverse. The bearing is `--transect-yaw`, else the axial mode of the flight's DLS yaws
      (`replay.transect_bearing`; Chile 86.1 / 266.1 deg, 78% of captures within 15 deg).
    - The GPS track over the last `motion_captures` 4 captures must be within `motion_tol_deg` 30 of the transect
      axis and >= `min_step_m` 1 m per capture.
    - Each switch between mapping and localisation only starts a new line.
    - Localisation-only captures skip detection, clean and indices; XFeat, registrations and the pose graph still run.
  - **Why this design:**
    - On the return home the drone keeps the transect yaw (-97 deg) while flying ~80 m sideways, then hovers and
      descends. Yaw alone would map it.
    - 15 deg rejected much of the first transect: its DLS yaw sits 13 deg off the bearing (99 vs 86.1 deg), the
      other five transects 2-4 deg.
    - **Per-capture image motion was tried first:** the shift from the XFeat registration with the previous capture,
      turned into a ground bearing.
      - On straight legs its direction scatters by 20-45 deg. The camera behaves as hard-mounted (inferred, not
        confirmed): at ~2.5 m per capture and
        H 51 m, 1 deg of pitch / roll moves the image by 0.9 m.
      - The DLS yaw also jumps 10-20 deg between captures at transect starts.
      - Chaining the image motion over 4 captures still split the transects into 14 segments; the GPS track gives 7
        (the six transects + 3 captures).
      - The GPS errors are mostly along-track (1 s capture times), so over ~10 m they change the length more than the
        direction.
      - Tested with scratch `gate_sim*.py` on the saved messages (not kept).
  - **Gate result:** 246 of 335 captures mapped. Localisation only: heading off 35, moving across 33 (return home,
    sideways moves), not moving 17 (hover / descent), start 4. Front-end ~80 ms on those vs ~145 ms.

    | Chile run | Mapped captures | Tree IDs | Wrong merges cross / within | Split IDs | IDs after merging < 2 m | Interior linked to previous |
    |---|---|---|---|---|---|---|
    | `replay` (no gate) | 335 | 464 | 18.2% / 1.3% | 0% | 452 | 81% |
    | `replay_transects` | 246 | 375 | 16.0% / 0.9% | 1% | 365 | 83% |

    The rest is about the same: 37 closures, correction median 7.4 m, online vs final 0.42 m.
  - **Tree confidence** (track management): `outputs.tree_quality` at the end, from the final poses;
    `Mapper.online_confident` during the flight (same test without the spread, for the video). Nothing is removed:
    unconfident trees are flagged in `trees.csv` / `trees.geojson` and drawn light (colour washed 70% to white) in
    both video panels, `map_final.png` and `map_final_detections.png`. `trees_confident.geojson` holds only the
    confident trees.
    - **Opportunities:** mapped captures whose frame holds the tree >= `conf_margin_m` 2 m inside its edges.
      **Detection ratio** = share of them in which the tree was detected.
    - **Confident:** not partial, >= `conf_min_sightings` 3 sightings, ratio >= `conf_min_ratio` 0.3, and interior
      sightings within `conf_max_spread_frac` 0.75 x the crown radius (RMS, radius from the fused outline area).
      `area_cv` is reported, not tested.
    - **Chile:** 134 confident of 375 IDs. About 150 trees are expected from the crowns per frame (14.7 per frame,
      ~1 per 100 m2, ~15,000 m2 covered).
    - Median detection ratio by the number of passes an ID is linked across: 1 pass 0.10 (222 IDs, median 2
      sightings out of 17 opportunities), 2 passes 0.42, 3 0.50, 4 0.68, 5 0.90. So low-ratio IDs are mostly
      fragments of trees that were not linked across passes, or unstable detections.
    - Confident trees only: cross-line wrong merges 11.3% (all IDs 16.0%), split IDs 0%.
    - **Rejected settings:**
      - Ratio 0.5 leaves 57 confident.
      - A fixed 1.5 m spread limit flagged 58 of the 89 trees with 12+ sightings, because spread grows with track
        length (median 0.49 m at 3-5 sightings, 1.8 m at 12+: pose error, relief of the tall pines). That limit
        tests the map's pose accuracy, not the association; hence the limit relative to the crown radius (spread /
        radius p90 0.85, p95 1.12).
    - Flight 0012 smoke test (30 captures, gate off): crowns F1 0.999 vs offline; 59 of 158 confident.
  - **Capture-order bug fixed** (`replay.scan`): capture times have 1 s resolution (SubSecTime is constant), and ties
    were left in file-system order.
    - Every earlier replay had pairs of captures swapped: 0012 8, 0011 6, 0010 4, Chile 13. Now the capture number
      breaks the tie.
    - Earlier results (`desktop_rt_final`, `live_*`, `map_*`, `chile_20_2/replay*`) used the swapped order and are
      not rerun. `replay_transects` already used the fixed order.
  - **`remap` fix:** a setting named on the command line now overrides the run's own value even when it equals the
    default (before, `--conf-min-ratio 0.3` was ignored once 0.3 was the default).
  - The tarballs were rebuilt with this code (log `online_mapper/results/make_tar_20261124.log`).
- **Online fragment absorption + live NDVI / PRI video (2026-11-24, user's request; "only the online version
  matters").**
  - **Confidence is now the online flag everywhere** (`Mapper.online_confident`): seen inside a frame at least once,
    >= 3 sightings, detected in >= 30% of its opportunities (counted online). `trees.csv` `confident` = that flag at
    the end of the flight. The spread test (0.75 x crown radius) is only reported (`scattered` column); final-pose
    opportunity recounting was dropped.
  - **Absorption** (`Mapper.absorb_fragments`, `--absorb` on by default). An unconfident tree joins a confident tree
    when:
    - >= `absorb_ios` 0.6 of its outline (most central sighting, current poses) lies inside the confident tree's
      outline;
    - the two were never seen in the same capture;
    - every line it was seen on is one of the confident tree's lines (`absorb_lines` same).
    - It runs every capture (trees of that capture), every 10 captures and after each loop closure (all trees), and
      at the end. Logged in `calibration.json` (`fragments_absorbed`, by trigger) and in the closure events.
  - **Why so strict** (tested by remapping saved messages; scratch `absorb_diag.py`, not kept):
    - Centroid-inside-outline alone on 0010 absorbed 46 fragments. 34 came from other lines, and a median 60% of the
      fragment's outline was inside. Cross-line wrong merges went 9.3% -> 56.9%: passes not yet tied are metres
      apart, so crowns land on the wrong neighbour.
    - With IoS >= 0.6 and lines tied directly (turn or closure): 0010 9.4% (11 absorbed), but Chile 16.0 -> 22.6%
      (132 absorbed).
    - Same line only: Chile 375 -> 350 IDs, 64 absorbed, 175 confident, wrong merges 16.7% / 1.3% (vs 16.0% /
      0.9%); 0010 9 absorbed, 9.4% / 2.9%.
    - So absorption trims within-pass fragments. Splits across passes (most of the remaining excess IDs: Chile 350
      vs ~150 expected) still need loop closures or better pass alignment.
  - **Video** (`treemap/video.py`), 2 x 2, scaled to <= 2560 px wide (`--max-width`):
    - top: the capture and the detection-count map, as before;
    - bottom-left: live NDVI map; bottom-right: live PRI map.
    - A tree is coloured once it is confident, with its health so far: NDVI pixel-weighted over interior sightings,
      PRI over sunlit foliage of sightings >= 30% sunlit. Unconfident trees are grey outlines.
    - NDVI uses the reference palette's blue ramp (steps 200-700, light = low), scaled to the final confident trees'
      2nd-98th percentile.
    - PRI uses a diverging scale around the flight median: red below (possible stress), grey midpoint, blue above.
      Hatched = confident but no sunlit PRI.
    - Crowns of confident trees carry "NDVI x / PRI y" in the capture panel.
    - Chile has no PRI: its panel says so.
    - Stills: `map_final_{detections,ndvi,pri}.png`.
    - The dataviz validator could not run (no node on this machine). Both ramps come from the reference palette's
      blue steps and red slot, but the PRI red arm was not validated.
  - **Absolute PRI on 0010-0012 is about -0.80** (528 nm reads 3-5x low, 570 nm ~3x high; see Data), so only its
    variation between trees means anything. That is why the colours are relative to the median; the labels show the
    raw value.
  - **Runs:** `online_mapper/results/run_absorb_20261124.sh` in tmux `-L aer1515` session `absorb`, started
    02:39.
    - Real-time replays with the transect gate of 0010 / 0011 / 0012 (`results/absorb_<F>/`), 0012 without the gate
      (`absorb_0012SET_nogate/`) and Chile (`chile_20_2/transects_absorb/`), each followed by its video.
    - Then `results/absorb_summary.md`, then the tarballs.
    - Logs: `results/run_absorb_20261124.log`, `results/logs_absorb/`.
    - Transect bearings from the DLS yaws: 0010 63.5 deg (90% of captures within 15 deg), 0011 65.6 (97%), 0012
      127.3 (56%: manual, so the gate makes ~half of its captures localisation only; hence the extra no-gate run).
    - Finished 03:17 (ALL DONE; tarballs rebuilt, 1.38 / 2.22 GB). Results (`results/absorb_summary.md`):

      | Run | Captures mapped | Tree IDs | Confident | Absorbed | Wrong merges cross / within | Front-end ms | Latency median / max ms |
      |---|---|---|---|---|---|---|---|
      | 0010 | 33 of 40 | 138 | 53 | 9 | 10.5% / 2.7% | 159 | 202 / 435 |
      | 0011 | 199 of 242 | 411 | 206 | 79 | 19.5% / 4.0% | 184 | 222 / 1178 |
      | 0012 | 108 of 142 | 378 | 169 | 28 | 12.0% / 4.1% | 190 | 224 / 745 |
      | 0012 no gate | 142 of 142 | 431 | 198 | 42 | 14.9% / 5.9% | 199 | 237 / 803 |
      | Chile 20_2 | 246 of 335 | 350 | 175 | 64 | 16.7% / 1.3% | 143 | 176 / 1412 |

    - **Absorption on vs off** (`remap ... --absorb false|true` of each gated run; the remap with it on reproduces
      the live run exactly). IDs off / on, wrong merges cross and within off / on:
      - 0010: 143 / 138, 8.9 / 10.5%, 2.4 / 2.7%;
      - 0011: 446 / 411, 18.8 / 19.5%, 3.0 / 4.0%;
      - 0012: 370 / **378**, 7.8 / 12.0%, 2.7 / 4.1%.
      - So absorption raises the wrong-merge rates on every flight and on 0012 even leaves more IDs. A likely cause,
        not checked: an absorbed neighbour's later crowns can no longer join the merged tree (one crown per capture)
        and start new IDs.
      - 0011's high cross-line rate is there without absorption too. The earlier live run had 11.5% (no gate, old
        capture order, no overlap removal).
    - **What the wrong-merge proxy measures** (`evaluate.map_metrics`): same-ID crown pairs, projected with the
      mapper's own final poses, whose outlines overlap < 0.3 of the smaller one. Cross-line = captures > 30 s apart
      with crown centres < 25 m; within-line = consecutive captures. Counted per crown pair, so long tracks weigh
      more.
      - It cannot tell a wrong ID from passes that are misaligned. Removing each capture pair's median same-ID
        offset (scratch `wrong_merge_diag.py`) drops the cross-line rate to 12.8% (0011) and 4.4% (0012, off).
    - **Check against the Pix4D mosaic (0011 only; scratch `mosaic_ids.py`, not kept).**
      - Method: crowns of the 130 captures registered to the mosaic are projected with those reference poses
        (`results/mosaic_compare/0011SET/registration/`, independent of the mapper).
      - Each crown is assigned to the mosaic R2b crown it overlaps (>= 0.5 of the smaller; best >= 2x the second).
      - Remaps with absorption off / on (446 / 411 trees):
        - cross-pass same-ID pairs on different mosaic crowns: 30.1 / 31.1% (all), 17.6 / 17.1% (centre within 10 m
          of nadir);
        - noise floor (consecutive captures): 5% / 4%;
        - sightings off their tree's main mosaic crown: 17.7 / 19.5% (all), 11.3 / 11.8% (near nadir);
        - IDs per mosaic crown: 2.96 / 3.06 (all), 1.99 / 2.03 (near nadir).
      - The proxy's "wrong" pairs are confirmed by the mosaic 81% of the time (96% near nadir). It misses some: 22% /
        13% of the pairs it passes land on different mosaic crowns.
      - Absorbed fragments: 6 on the host's mosaic crown, 8 on another, 65 not checkable.
      - So absorption brings no measurable gain against the mosaic. Splits remain the main error: each mosaic crown
        carries ~2-3 IDs.
    - **Figure (user's request):** `online_mapper/results/mosaic_compare/0011SET_absorb/map_on_mosaic.png`
      (`scripts/figure_map_on_mosaic.py`, run `absorb_0011SET`).
      - Chance overlap is high in this closed canopy: an outline moved 6-12 m still lands on a mosaic crown 48% of
        the time.
      - **Final map** (moved by one similarity from the 109 consistent registered captures: scale 1.059, -0.02 deg,
        ~4.4 m shift; captures still 2.9 m off, median): 76 of 200 confident trees (38%) match a mosaic crown
        one-to-one at IoU >= 0.3, vs 28% by chance. Median IoU 0.44.
      - **Interior sightings with registered poses:** 73% on a mosaic crown, vs 48% by chance and 59% with the map's
        own poses.
      - In the zoom, one tree's sightings stack on one mosaic crown (IDs 77, 78, 82, 100). Splits show as two IDs on
        one crown (100 / 847, 78 / 825, 94 / 846).
      - So crowns and camera model are right; the map's poses (passes metres apart) are what misplaces trees.
- **Lines = passes, gate on by default, line_done (2026-11-24 evening, user's request).**
  - User: future flights are lawnmower missions with 180 deg heading changes at the ends; 0011 was a manual flight
    with one heading, so for 0011 only the direction of travel may be used; reversal threshold 135 deg.
  - Built (`frontend.py` `line_of` / `line_heading`, `config.py`): `line_mode` 'reversal' (default): a new line
    when the heading has turned by more than `line_reverse_deg` 135 from the current pass direction (the transect
    bearing T or T + 180; the first line takes the closer one), or after a pause > `line_gap_s` (6 -> 60 s).
    `line_heading` 'dls' (default) or 'track' (direction of travel over the last 4 captures). Gate switches no
    longer start lines. `line_mode` 'turn' = the old rule. 0011 gets 'track' from
    `data/flight_0011SET/settings.json` (per-flight overrides read by `treemap replay`, command line wins; written by
    `make_online_mapper.py`). Offline check on the recorded headings: lines 0010 7 -> 2, 0011 30 -> 12 (the 12
    passes), 0012 19 -> 5 (0098-0148 one line: sideways / backwards stretches at the end keep the yaw), Chile 27 -> 6.
  - The transect bearing is computed whenever the gate or the line rule needs it.
  - **Gaps (user's question):** `line_gap_s` 6 s was a heuristic of the prototype (2026-11-23). The gaps are the camera
    not capturing (capture numbers continue): 6-20 s, mostly at turns, sometimes mid-pass (0011: 10 s at
    0021 -> 0022, 20 s at 0121 -> 0122, no heading change). On Chile the 13 s gap 0081 -> 0094 is 12 captures removed
    by the altitude gate. With passes from the heading, only a long break (> 60 s) starts a line.
  - `transect_gate` default True. The bearing (unless `--transect-yaw`) is the axial mode of the DLS yaws of the whole
    flight, read before the replay starts: a look-ahead standing in for the mission plan; a live flight must give
    `--transect-yaw` (an online estimate is not built).
  - **line_done:** the front-end counts queued cross-line registrations per line; once a line has ended and its
    count is 0 it sends `line_done` and the mapper decides that line's loop closures then (`Mapper.handle` /
    `line_done`; runs without these messages keep the old trigger). So on a slow board a queue delay postpones the
    decision instead of deciding on incomplete evidence. Registrations already run whenever the GPU is idle,
    including on localisation-only turn captures (the user's suggestion "register when no crown detection is
    needed" is what the queue does).
  - **Queue report:** capture messages carry `deferred_queue`, pair messages `t_done` / `queue_left`;
    `evaluate.queue_metrics` -> `evaluation.md` "Cross-line registrations: waiting in the queue" (delay median / p90
    / max, share done before the next capture, longest queue, captures into the next line at each line_done), plus
    loop closures, edge-only removals and the GPS lag in the map section. README tells the user what to look for on
    the Orin. Smoke test (0011, 45 captures): delay median 0.06 s, 100% before the next capture, queue max 4.
  - **0010 makes no loop closure with pass lines** (2 lines; 37 registrations pass 1 <-> pass 2, many with thousands
    of inliers). The offsets they imply drift along the pass (0-2 m, a 5-6.6 m stretch at captures 0087-0088, then
    0-2.4 m), so the largest agreeing cluster is 12 of 27 / 17 of 37 at the checks (half needed). The old split
    closed it only through 3 turn-capture registrations. A local rule (half of the registrations whose newer capture
    is within +-W captures; scratch `local_rule.py`) restored 2 closures on 0010 and 22 on 0011, but made poses vs
    Pix4D worse (0011 pass offset 1.80 -> 2.22 m (W 3) / 2.08 m (W 5), consecutive p90 4.84 -> 8.70 / 5.99 m; 0010
    median 2.08 -> 3.15 / 3.73 m). Kept the whole-pass rule.
  - **0012 got worse with pass lines (first final run): cross-line wrong merges 6.8% -> 16.1%.** Cause: fragment
    absorption. Its "fragment seen only on the confident tree's lines" safeguard assumed short lines; with one line
    per pass (turns included; 0012's last line 0098-0148 also holds the flight back over earlier ground) it lets
    fragments of other passes in. Remaps of lines_0012: absorption off 6.2%, edge clean-up off 17.1%, both off 7.7%;
    lag_edge_0012 (old lines): off 5.0% vs on 6.8%. Absorption off with pass lines: 0010 10.9 -> 6.4%, 0011 10.2 ->
    10.0% (poses vs Pix4D unchanged), 0012 16.1 -> 6.2%. **`absorb` now defaults to False.**
  - Also added `cross_same_line_dt` 30 s: captures of the same line taken > 30 s earlier are loop-closure
    candidates (a line revisiting its own ground). On 0012 it adds only 3 of 439 pairs (the flight back overlaps
    older passes more than its own line) and changes nothing; kept as a safeguard.
  - User (2026-11-24 evening): every flight (0010-0012) was flown manually, and the transect gate works fine on them;
    the "0012 without the gate" run is not needed (skipped in the final batch).
  - Final runs (absorption off; the first attempt with absorption on was stopped after 0012):
    `results/run_lines_20261124.sh` -> `results/lines_<F>/`, `chile_20_2/transects_lines/` (+ videos),
    `results/lines_summary.md` (vs the lag_edge runs), then the tarballs. Real-time, RTX 4070:

    | Flight | Lines before / now | Loop closures | Tree IDs | Confident | Wrong merges cross | Within | GPS lag | Cross-line registrations before the next capture | Latency median / max ms |
    |---|---|---|---|---|---|---|---|---|---|
    | 0010 | 7 / 2 | 2 / 0 | 92 / 144 | 53 / 56 | 10.0 / 6.4% | 2.3 / 2.0% | +0.01 s | 100% | 187 / 279 |
    | 0011 | 30 / 12 | 19 / 20 | 289 / 281 | 193 / 188 | 16.2 / 10.0% | 3.5 / 1.9% | -0.56 s | 100% | 216 / 1151 |
    | 0012 | 19 / 5 | 10 / 12 | 235 / 241 | 167 / 162 | 6.8 / 6.2% | 3.3 / 3.6% | +0.08 s | 100% | 220 / 630 |
    | Chile | 27 / 6 | 37 / 27 | 297 / 301 | 175 / 185 | 16.7 / 12.8% | 1.4 / 0.8% | -0.57 s | 100% | 175 / 1446 |

    0010 has no loop closure (see above), so its edge-only trees are not removed (more IDs).
- **Ground truth for evaluating the mapper (discussion 2026-11-24, user's question; web search, nothing built).**
  - **Public data:** no dataset found with raw UAV frame sequences plus per-tree identities across frames.
    - Tree-crown sets are orthomosaic-level: Quebec Trees (Zenodo 8148479: RGB orthomosaics on 7 dates, point clouds,
      crown polygons), BAMFORESTS (27k crowns, DSM), and HeideBench (multispectral orthomosaics with RTK).
    - Field data: Lefebvre & Laliberte 2024 on FRDR (plantations; height / DBH measurements) and Dubrovin et al. 2024
      (UAV LiDAR + RGB, stem points).
    - Frame-to-frame tracking sets track fruit (APPLE MOTS), not trees. None has 528 / 570 nm.
  - **`../detectree2/datasets/Mosaic/` holds only the five orthomosaic bands:** no Pix4D camera poses, DSM or GCPs.
  - **Proposed evaluation, in order:**
    1. Hand-label the trees on the 0010 / 0011 mosaic in CVAT, pre-filled with the 183 R2b mosaic crowns.
    2. Score the final map against those labels: one-to-one tree matching after removing the common map-to-mosaic
       shift (P / R / F1, count ratio, position error, split and merge rates).
    3. Score association with pairwise precision / recall over sightings (cross-pass and within-pass), or IDF1 /
       HOTA, via the frame-to-mosaic registration.
    4. OpenDroneMap on the raw captures for poses + DSM: relief-correct projection into every frame, and mosaics for
       0012 / Chile.
    5. Repeatability without labels: 0010 vs 0011 mapped independently over the same area.
    6. Next field campaign: GCPs, RTK-surveyed tagged trees, a reflectance panel and leaf-level measurements, the
       only way to validate health values.
- **Plan: separate image stitching from crown mapping (discussion 2026-11-24, user's idea; nothing built).**
  - **What the mapper does now (checked in code):**
    - Poses come from XFeat matched over the whole frame, not only inside crowns. Each pair is fitted with a 2D
      similarity (`features.register`); GPS + heading is only a gate (10 m / 10 deg / 10%) and a prior factor.
    - Crowns are linked by outline IoU under that similarity. Interior crown observations are also factors in the
      same pose solve, so a wrong crown link can pull poses.
    - The 2D model treats the canopy as a plane. Within a pass that is fine; across passes (15-25 m apart, tall
      crowns) parallax breaks it. Per-line offsets of 1-9 m vs Pix4D; cross-pass registration 24 of 120.
  - **Proposed architecture:**
    - A: pose + surface from image features only (3D: triangulated tie points, windowed bundle adjustment with GNSS /
      DLS priors, loop closures verified in 3D, e.g. PnP).
    - B: crown detection, unchanged.
    - C: crown mapping, consuming both. Outlines projected with A's poses onto A's surface (relief-corrected),
      clustered in map space (one crown per capture per tree), re-clustered when A revises poses. No crown factors in
      the pose solve.
  - **Order:**
    1. OpenDroneMap on Chile (and 0010-0012): reference poses, DSM, orthophoto.
       - Docker works for this account; `opendronemap/odm:latest` (ODM 3.6.2) pulled 2026-11-24 (see "Patch
         replay + ODM orthomosaic"). 12 cores, 31 GB RAM, 147 GB free disk.
       - Pix4D is commercial and not installed.
    2. Quick ablation via `remap`: pose solve without crown factors, scored against the mosaic-registered poses.
    3. Offline decoupled mapper on ODM poses + DSM: the upper bound, and a test of whether poses are the bottleneck.
    4. Online module A, validated against ODM's poses.
- **Capture timing and a GPS lag (2026-11-24, user's question whether timestamps affect the pipeline; scratch
  `time_check.py`, `lag_check.py`, not kept).**
  - **Where the mapper uses capture time** (EXIF `DateTimeOriginal`, 1 s): capture order (ties broken by capture
    number), new line after a gap > `line_gap_s` 6 s, the GPS-step sigma (x max(1, dt / 2 s)), replay pacing, and
    the evaluation's cross-line rule (> 30 s). All tolerate 1 s errors. Detection, features, health, the DLS running
    median, the transect gate and the video are per capture, not timed.
  - **A millisecond clock exists:** XMP-DLS `TimeStamp` (ms since boot) in every capture of 0010-0012 and Chile;
    always increasing, and it agrees with the EXIF seconds to within 1 s. `SubSecTime` is not a fraction of a second
    (a counter, ~200 per second, that reads as a constant `.7997...`). It differs by up to ~90 ms between the band
    files of one capture; the mean over bands fits the GPS track best (0012 along-track p90 1.40 m vs 1.60 m for
    900 nm alone).
  - **With it the GPS tags move smoothly.** Each tag vs the position interpolated in time from its two neighbours,
    along track median / p90 (across track 0.03-0.05 m for both clocks):

    | Flight | EXIF 1 s | DLS ms | Interval (DLS) median |
    |---|---|---|---|
    | 0010 | 2.75 / 7.24 m | 0.75 / 3.23 m | 2.29 s |
    | 0011 | 0.73 / 6.09 m | 0.37 / 1.44 m | 1.85 s |
    | 0012 | 1.17 / 7.35 m | 0.49 / 1.60 m | 1.42 s |
    | Chile 20_2 | 0.33 / 1.83 m | 0.17 / 0.56 m | 0.98 s |

    A later check (2026-11-24 evening) over all 142 replayed captures of 0012 gives a median interval of 1.09 s by
    the 900 nm clock (p10 0.65 s, 48% under 1 s). The 1.42 s above came from that day's scratch interpolation check.

    So the tags are not noisy from capture to capture; what the 1 s clock hides is timing, not GPS noise.
  - **A speed-proportional along-track offset (0011 vs the mosaic-registered poses, 117 captures):** GPS pose -
    Pix4D pose fitted as shift + lag x velocity gives **lag -0.6 s** (the GPS tag lies ~0.6 s x speed ahead of where
    the image was taken; same with either clock). Residual median / p90: shift only 4.96 / 11.99 m, shift + lag 3.23 /
    9.42 m; similarity + lag 3.20 / 8.12 m (scale 0.962, +1.3 deg).
    - Passes flown in opposite directions are then offset by ~2 x 0.6 s x speed (~4 m at 0011's 3.6 m/s): part of
      the 1-9 m per-line offsets.
    - Timing lag or a speed-dependent camera tilt (a hard-mounted camera pitches with the drone): the same correction
      for the mapper either way. The step factor cancels it within a line; nothing corrects it across lines except
      cross-line ties.
  - **Built (2026-11-24, user's request; the user said to leave the Pix4D / ODM plan for now):**
    - `tiff.py`: `BandMeta.clock` (DLS `TimeStamp` / 1000) and `CaptureClock` (first capture anchored at its EXIF
      second + 0.5 s; re-anchored if the clock is missing, runs backwards or drifts > 1.5 s from the EXIF time).
      `replay.scan` and the front-end use the mean clock over the capture's band files, so replay pacing, line gaps
      and the GPS-step sigma use millisecond intervals. Messages carry `t` (clock), `t_exif` and `clock`.
    - `solver.py`: `gps_velocity` (central difference of the tags over neighbours within `vel_max_dt` 3 s) and one
      lag unknown: GPS prior and GPS step use g = tag + lag x velocity. Solved in every full solve (loop closures,
      end; `solve_gps_lag`, prior `sigma_gps_lag_s` 1 s at the start value = `--gps-lag-s` or camera.json
      `gps_lag_s`, else 0), held in window solves; a new capture's starting pose is lag-corrected.
    - Along-track sigmas = cross-track: `sigma_gps_along` 4.0 -> 1.5, `sigma_step_along` 3.0 -> 0.7 (defaults).
    - Outputs: `calibration.json` `gps_lag_s` (start, final, after each full solve), `capture_clock`,
      `capture_correction_from_lag_corrected_gps_m`; `captures.csv` lag-corrected GPS columns.
  - **Test (remaps of the morning's `absorb_*` / Chile `transects_absorb` messages with the clock written in; scratch
    `retime.py`, `pose_eval.py`, not kept).** Regression: old messages with the lag held at 0 reproduce the morning
    runs exactly. Old = EXIF time, no lag, sigmas 4 / 3 m; new = clock + solved lag + along = cross:

    | Flight | Solved lag | Tree IDs old / new | Wrong merges cross old / new | Within old / new | Confident old / new |
    |---|---|---|---|---|---|
    | 0010 | +0.07 s | 138 / 134 | 10.5 / 9.7% | 2.7 / 2.8% | 53 / 54 |
    | 0011 | -0.60 s | 411 / 400 | 19.5 / 16.4% | 4.0 / 4.0% | 206 / 197 |
    | 0012 | +0.08 s | 378 / 370 | 12.0 / 7.7% | 4.1 / 3.3% | 169 / 170 |
    | Chile | -0.58 s | 350 / 354 | 16.7 / 16.7% | 1.3 / 1.3% | 175 / 177 |

    - 0011 capture positions vs the Pix4D-registered ones (130 captures, after one similarity for the flight), median
      / p90: old 3.53 / 10.34 m, new 2.91 / 8.42 m; offset between passes (median per-line mean) 2.68 -> 2.20 m;
      consecutive motion p90 9.50 -> 7.99 m. Raw GPS tags 4.89 / 10.88 m.
    - The mapper's own lag on 0011 (-0.60 s, no Pix4D input) matches the Pix4D fit (-0.6 s). It settles within ~80
      captures online (first full solve at capture 26: -0.82 s).
    - Separating the parts: the clock alone changes nothing measurable; the lag with the old loose along-track sigmas
      only reaches -0.30 s on 0011 (poses absorb the offset) and helps nothing; along = cross without the lag gives
      the same wrong-merge rates (0011 16.4%, 0012 8.3%) but no pose gain vs Pix4D (3.53 / 10.80 m). So the tight
      sigmas move the wrong-merge proxy, the lag the pose accuracy. Sigmas 2.0 / 1.0 were worse on 0010 (14.8%) and
      0012 (13.9%).
    - The lag differs by flight (0011 and Chile ~-0.6 s, 0010 and 0012 ~+0.07 s), so it is solved per flight, not
      fixed in camera.json (which can still give a start value). 0010 vs Pix4D: 14 captures, -0.2 s, too few to
      judge; 0012 has no mosaic. Why 0010 / 0012 differ is not known.
  - First real-time replays with these changes (`results/run_lag_20261124.sh`, stopped after 0011 when the edge-only
    clean-up below was requested): `results/lag_0010SET` (lag +0.07 s, 134 IDs, 54 confident, wrong merges 9.7% /
    2.8%) and `results/lag_0011SET` (lag -0.60 s, 404 IDs, 198 confident, 16.3% / 3.8%, closures 17 -> 19; vs Pix4D
    2.91 / 8.49 m, passes 2.20 m apart; latency median 223 ms, max 1.26 s).
- **Loop closures: trigger and edge-only clean-up (2026-11-24, user's requests).**
  - The user asked for a loop closure at every line change. The check already runs at every line change (plus every
    10 captures and at the end); what fails is evidence, not timing (see the correction under "Loop closures"
    above). Two options were offered (drop the periodic check; or accept a line's closure on weaker evidence, e.g. 2
    agreeing registrations); the user has not chosen, so the trigger is unchanged.
  - Which captures are tried as cross-line partners: for each new capture, earlier captures of other lines whose GPS
    footprint (raw GPS + DLS yaw + offset) covers >= 30% of the new one's, excluding the 1-2 consecutive partners;
    the 4 nearest by footprint centre (so often all from the nearest earlier pass). Localisation-only captures are
    candidates too. Registered when the GPU is idle (XFeat, b turned to a's heading by quarter turns, RANSAC
    similarity; >= 20 inliers, within 10 m / 10 deg / 10% of the prediction, forward-backward < 5 px).
  - **Edge-only clean-up (built):** `Mapper.drop_edge_only`, settings `closure_drop_edge_only` (on) and
    `edge_drop_keep_recent` (2). At every accepted closure, after merges / overlap removal / absorption / re-solve,
    unconfident trees whose every sighting is cut by a frame edge are removed (crowns -> `suppressed_crowns.csv`
    with a `reason` column; `drop_tree(..., reason)`; `calibration.json` `dropped_trees_by_reason`, per closure
    `edge_only_dropped`; video banner). Trees seen in the last 2 captures are spared (still in view). Every edge-only
    tree is unconfident (confidence needs an interior sighting). Edge-only trees have no crown factors, so poses do
    not change and no re-solve is needed.
  - Test (remaps; off reproduces the runs exactly; 0012 / Chile from the retimed messages with the new sigmas given
    explicitly, since `remap` takes the source run's settings):

    | Flight | Tree IDs off / on | Removed at closures | Edge-only trees at the end off / on | Confident off / on | Wrong merges cross / within off -> on |
    |---|---|---|---|---|---|
    | 0010 | 134 / 92 | 47 | 47 / 7 | 54 / 53 | 9.7 / 2.8% -> 10.0 / 2.3% |
    | 0011 | 404 / 289 | 293 | 127 / 5 | 198 / 193 | 16.3 / 3.8% -> 16.2 / 3.5% |
    | 0012 | 370 / 233 | 201 | 139 / 0 | 170 / 165 | 7.7 / 3.3% -> 6.8 / 2.8% |
    | Chile | 354 / 297 | 143 | 60 / 0 | 177 / 175 | 16.7 / 1.3% -> 16.7 / 1.4% |

    - Removed > edge-only at the end: a removed tree's crowns cannot be linked any more, so the same edge-of-strip tree
      can start a new edge-only ID and be removed again at the next closure.
    - 0011 poses vs Pix4D unchanged (2.94 / 8.51 m vs 2.91 / 8.49 m). The edge-only trees left at the end were seen
      after the last closure.
    - Cost: 1-5 fewer confident trees per flight (a removed tree can no longer be confirmed by a later pass).
  - **Cross-line registration timing (user's question: must they wait in a queue?):** in every real-time desktop
    replay 100% of cross-line registrations finished before the next capture arrived (4 per capture; matching ~10 ms
    on the GPU + RANSAC / forward-backward 6-27 ms on the CPU, vs front-end ~150-200 ms in a 0.9-1.9 s median
    interval). A parallel GPU thread would only share the one GPU (slowing detection); periodic batching would only
    delay them. Movable: the CPU part (RANSAC) to a worker. On the Orin (detection ~354 ms) the idle time may run
    short at 1 s intervals: measure there.
    - Measured on the Orin (2026-11-24): it does run short. On passes captured every 0.7-0.9 s, only 40-56% of
      registrations finish before the next capture, the queue reaches 90-113, and loop closures come late or fail.
      Tegrastats shows the GPU 27-36% busy and the CPU 10-13%, so a worker for the CPU parts is worthwhile after
      all. See "Online mapper on the Orin Nano".
  - **0011 was flown with constant camera yaw:** DLS yaw ~-113 deg on every pass while the GPS track alternates
    -113 / +53 deg (every other pass flown backwards); so all 0011 loop-closure pairs had k = 0 (no turn). 0012 and
    Chile turn the nose at each end (yaw follows the track; 0012 has a few sideways / backwards stretches).
  - **What starts lines now** (new line: DLS yaw change > 30 deg between consecutive captures, gap > 6 s, or a
    transect-gate switch): 0011 30 lines for 12 passes (15 with <= 3 captures; causes: gate switch 23, gap 4, ...);
    0012 19 lines (10 short; gate switch 7, yaw + gap + gate 6, ...), 12 without the gate; Chile 27 lines for 6 passes
    (14 short; yaw jump 12, gate switch 9, ...). The short turn lines are where closures fail the agreement rule.
    The user proposed a new line only at a ~180 deg turn (lawnmower missions); recommended: lines = passes, from the
    direction of travel (GPS track), not yaw (0011 never turns its nose); not built yet.
  - **XFeat match figures** (`scripts/figure_xfeat_matches.py`, matches recomputed on the run's saved frame E JPEGs):
    `online_mapper/results/figures/xfeat_matches_consecutive.png` (0011 IMG_0015 -> 0016: 4959 matches, 235 kept by
    RANSAC; live 308 of 5682) and `xfeat_matches_loop_closure.png` (0011 IMG_0151, line 19 flown NE <-> IMG_0166,
    line 21 flown SW, 29 s apart: 5438 / 338; live 442 of 6482, accepted in a closure). ~95% of mutual-nearest-
    neighbour matches are rejected; inliers cover the overlap only, across crowns and gaps.
  - Real-time replays with everything (clock, lag, sigmas, clean-up): `results/run_lag_edge_20261124.sh` ->
    `results/lag_edge_<F>/`, `lag_edge_0012SET_nogate/`, `chile_20_2/transects_lag_edge/` (+ videos),
    `results/lag_edge_summary.md` (its first version had the wrong run folders; regenerated), then the tarballs.
    Old = the morning's `absorb_*` runs:

    | Flight | GPS lag | Tree IDs old / new | Confident old / new | Edge-only at the end old / new | Removed at closures | Wrong merges cross old / new | Within old / new | Latency median / max ms |
    |---|---|---|---|---|---|---|---|---|
    | 0010 | +0.06 s | 138 / 92 | 53 / 53 | 49 / 7 | 47 | 10.5 / 10.0% | 2.7 / 2.3% | 199 / 350 |
    | 0011 | -0.59 s | 411 / 289 | 206 / 193 | 126 / 5 | 293 | 19.5 / 16.2% | 4.0 / 3.5% | 219 / 1150 |
    | 0012 | +0.07 s | 378 / 235 | 169 / 167 | 151 / 0 | 196 | 12.0 / 6.8% | 4.1 / 3.3% | 228 / 677 |
    | 0012 no gate | +0.07 s | 431 / 303 | 198 / 198 | 139 / 7 | 244 | 14.9 / 13.4% | 5.9 / 4.3% | 233 / 781 |
    | Chile | -0.59 s | 350 / 297 | 175 / 175 | 57 / 0 | 143 | 16.7 / 16.7% | 1.3 / 1.4% | 182 / 1588 |

    0011 capture positions vs Pix4D: 3.53 / 10.34 m (old) -> 2.94 / 8.51 m (median / p90 after one similarity).

- **Patch replay + ODM orthomosaic, 0012SET captures 0086-0088 + 0106-0110 (2026-11-24, user's request: count
  crowns on an orthomosaic of the same captures and compare with the map).** Folder `online_mapper/results/patch_0012SET/`;
  `run_patch.sh` there has the commands.
  - **Patch:** 0086-0088 on the SE pass, 0106-0110 on the NW pass back, ~5-6 m to the side, so forward and side overlap
    are both heavy.
  - **Replay:** the 8 captures hard-linked as `raw/flight_0012SET/000/` (the folder name gives the flight name 0012SET),
    `--calib data/flight_0012SET`, default settings (no transect gate), real time.
    - 148 crowns, F1 0.993 vs the offline detector; 2 lines, tied by one loop closure at the end (4 of 4 cross-line
      registrations agree, 0.3 m apart; 7 trees merged).
    - **52 tree IDs:** 18 confident, 18 only ever seen cut by the frame edge (`map/evaluation.md`).
  - **ODM 3.6.2** (Docker, CPU, ~5 min) on the 8 stored frame-E images:
    - JPEG q98 with GPS in EXIF. Make "AER1515", so ODM does not treat them as MicaSense multispectral.
    - Camera fixed to `K_new` (`--cameras` keyed by OpenSfM's camera ID, `--camera-lens brown`,
      `--use-fixed-camera-params`). ODM rejects the `all` key (needs >= 6 ID parts).
    - All 8 images reconstructed, 1713 sparse points; orthophoto 2.6 cm/px, EPSG:32617.
  - **ODM pitfalls:**
    - The default `--crop 3` cut ~1/3 of the patch: use `--crop 0`.
    - Outside the images ODM extends its 2.5D mesh with stretched texture. The figure masks the orthomosaic to ODM's
      own image footprints (465 m2 removed); what is left covers 96% of the mapper's footprint union.
    - The container writes as root: chown afterwards (`docker run --entrypoint chown ...`).
  - **ODM's georeference is off:** its cameras tilt 7-15 deg (all leaning roughly south) and its sparse points slope
    5 deg. With two lines ~5 m apart, the GPS centres barely constrain roll about the flight axis, so image centres
    land ~7 m from the mapper's.
    - The orthomosaic's internal geometry is barely affected (cos tilt ~1%).
    - `figure_patch_ortho_map.py` maps the tree map onto it with one similarity on 5 pixels per capture: scale 0.986,
      -3.5 deg, residual median 0.9 m, max 3.3 m (frame corners). Outlines sit on the visible crowns in the centre.
  - **Outputs** in `figures/`: `map_vs_ortho.png` (orthomosaic | map | overlay), `ortho.png` (clean, native resolution),
    `ortho_grid.png`, `map.png`, `overlay.png` (same extent and 5 m grid), `counts.md` (per tree: confident, partial,
    sightings, area, NDVI), `alignment.json`. The hand count on the orthomosaic is the user's.
  - **Follow-up (user's questions: does it fit only because the map is small; is the map's GPS far off without the
    placement?).** Scratch `pose_vs_odm.py` (not kept): the same 8 captures as placed by each map, vs ODM, 5 pixels per
    capture.

    | Placed by | Residual after one similarity, median / max | Offset between the two passes | Scale to ODM |
    |---|---|---|---|
    | patch map | 0.90 / 3.3 m | 0.6 m | 0.986 |
    | full-flight maps (`absorb_0012SET{,_nogate}`, `map_0012SET`; code before the GPS lag) | 0.92-0.98 / 2.9-3.4 m | 1.2-1.6 m | 1.01-1.07 |
    | raw GPS + DLS yaw + mount offset | 3.9 / 10.8 m | 10.1 m | 0.973 |

    - So locally the full-flight map is as good as the patch map. What a patch cannot show is the whole-flight
      consistency (0011 vs Pix4D: 2.9 m median per capture, p90 8.5 m, passes metres apart) and splits across passes.
    - **Absolute offset, map vs ODM 7.6 m, mostly ODM's:**
      - ODM's camera centres are within 1-2 m of the GPS tags, but its image centres are 6-10 m south: cameras
        tilted 9-15 deg toward 196-226 deg, perpendicular to the flight lines (123 / 303 deg). With all camera
        centres on two close lines, the GPS fit leaves exactly that rotation free.
      - The mapper moved image centres 2.5-5 m forward along the track on both passes (timing lag / forward pitch;
        2-3 m from the lag-corrected tags at the solved 0.44 s; 0109 is the outlier at 9.4 m).
      - The absolute error of the map cannot be measured on 0012 (no ground control).
    - Trees 43 / 44: detected side by side in 0107 and 0108; 43 was missed in the other captures, where 44's mask
      covered its area, so 44's fused outline (vote over its 6 sightings) takes part of 43.

### Online mapper on the Orin Nano (2026-11-24 evening; the user's runs, analysed the same evening)

Results: `online_mapper_results_orin/` (from `online_mapper_results_orin.zip`); analysis scripts, the reordered
messages and the light files of six desktop remaps are in `online_mapper_results_orin/analysis/`.

- **Runs.** All used the final tarball code: gate on, lines = passes, absorption off. Real time (`--speed 1`), 300
  proposals.
  - `orin_0012`: flight 0012, 4 cross-line partners.
  - `orin_0012_p2`: flight 0012, `--cross-partners 2`.
  - `orin_0011`: flight 0011, `line_heading` track from its `settings.json`.
- **Board:** 15 W, L4T R36.4.4, torch 2.8.0, CUDA 12.6, the jetson_bench venv.
- **Completeness:** no capture dropped. Every cross-line registration was done by the end of the flight (12 / 2 / 3
  left at the last capture, finished 0.4-2.7 s later).
- **Crowns are the desktop's.**
  - 0012: 1961 crowns, P / R vs offline 0.991 / 0.760, the same as the desktop. Recall < 1 because localisation-only
    captures get no detection.
  - 0011: 3063 crowns vs the desktop's 3064.
- **Front-end per capture, 0012 (median ms):**

  | Stage | Orin | RTX 4070 | Ratio |
  |---|---|---|---|
  | Detection (R2b, 300 proposals) | 356 | 44 | 8.1x |
  | XFeat, 3 channels x 8000 keypoints | 118 | 15 | 8x |
  | Consecutive registrations (2 partners) | 303 | 68 | 4.5x |
  | per pair: matching on the GPU / RANSAC + forward-backward on the CPU | 74 / 82 | 10 / 26 | 7.4x / 3.2x |
  | Features of capture b turned by quarter turns (only when needed) | 151 | 18 | 8.4x |
  | NDVI / PRI + outlines | 89 | 34 | 2.6x |
  | Read, parse, reflectance, align, frame E, clean | 94 | 37 | 2.5x |
  | **Front-end total, mapped / localisation-only capture** | **958 / 522** | 197 / 119 | 4.9x |

  - This is the first XFeat measurement on the Orin. The 2026-11-23 estimate was ~120 ms for three channels.
  - **RANSAC is slow because of the inlier share.** Only 1.9% (0012) / 4.4% (0011) of ~4800 matches are inliers.
    So `cv2.estimateAffinePartial2D` runs near its 5000-iteration cap, twice per pair (forward and backward check):
    82 ms per pair on 0012, 66 ms on 0011.
  - **Neither processor is saturated.** CPU mean 10-13% over the 6 cores (busiest core 41-47%); GPU mean 27-36%
    (tegrastats). The front-end is one serial thread that alternates between CPU and GPU.
  - **Board:** 9.7-9.9 W while the GPU is busy (peak 11.4-12.5 W); max 56-57 C.
  - **Memory:** RAM peak 5.1-5.5 of 7.6 GB (2.6-3.4 GB already in use at the start); swap peak 0.27-0.93 GB; torch
    reserved 1.3 GB.
- **The capture interval decides whether it keeps up** (`analysis/queue_timeline.py`).
  - **Intervals:** by the sensor clock (median per pass), 0012 passes 0-3 and 0011 passes 1-5 were captured every
    0.7-0.9 s. 0011 pass 0 was 1.3 s. The later passes were ~2.0 s (0012 pass 4, 0011 passes 6-11). Over all 142 captures of 0012 the median is
    1.09 s (p10 0.65 s; 48% under 1 s).
  - **At 0.7-0.9 s** the front-end alone (~0.95 s) is slower than the camera.
    - Captures wait for the front-end: backlog up to 5, latency p90 3.2-5.0 s.
    - No idle time is left for cross-line registrations, so their queue grows through the pass: 0012 reached 45 /
      71 / 90 at the ends of passes 1-3; 0011 reached 113.
    - The queue drains in the turns and on the 2 s passes.
  - **At ~2 s** the queue stays at 4 (each capture's registrations are done before the next capture) and nothing
    backs up.
  - **On average the work fits:** the front-end takes 44-45% of the flight time and cross-line registrations
    another 25-30% (0012 75% busy, 0011 70%).

  | Run | Registrations | Done before the next capture | Delay median / p90 / max | Captures late, max | Queue max | Front-end backlog max | Latency median / p90 / max |
  |---|---|---|---|---|---|---|---|
  | 0012, desktop (`lines_0012SET`) | 439 | 100% | 0.11 / 0.18 / 0.22 s | 0 | 4 | 1 | 0.22 / 0.31 / 0.63 s |
  | 0012, Orin | 439 | 40% | 4.7 / 19.8 / 23.0 s | 22 | 90 | 5 | 1.29 / 4.97 / 6.57 s |
  | 0012, Orin, 2 partners | 227 | 52% | 0.8 / 17.0 / 21.6 s | 21 | 44 | 5 | 1.32 / 4.85 / 6.56 s |
  | 0011, desktop (`lines_0011SET`) | 849 | 100% | 0.07 / 0.14 / 0.18 s | 0 | 4 | 1 | 0.22 / 0.29 / 1.15 s |
  | 0011, Orin | 849 | 56% | 0.6 / 29.3 / 33.9 s | 29 | 113 | 3 | 1.06 / 3.21 / 4.76 s |

- **Maps (live runs):**

  | Run | Loop closures | Tree IDs | Confident | Edge-only trees at the end | Wrong merges cross / within | Online vs final position, median / p90 | GPS lag |
  |---|---|---|---|---|---|---|---|
  | 0012, desktop | 12 | 241 | 162 | 0 | 6.2 / 3.6% | 0.02 / 0.04 m | +0.08 s |
  | 0012, Orin | 7 | 259 | 162 | 18 | 9.6 / 2.1% | 0.20 / 1.44 m | +0.09 s |
  | 0012, Orin, 2 partners | 8 | 248 | 169 | 0 | 8.5 / 1.9% | 0.08 / 0.30 m | +0.10 s |
  | 0011, desktop | 20 | 281 | 188 | 0 | 10.0 / 1.9% | 0.14 / 0.55 m | -0.56 s |
  | 0011, Orin | 16 | 303 | 192 | 0 | 15.1 / 2.2% | 0.07 / 0.23 m | -0.59 s |

- **Remap test: is the delay what costs map quality?** (`analysis/reorder.py`, `run_remaps.sh`, `remaps/`.)
  - Method: the mapper alone, on the desktop, on each Orin run's front-end messages, (a) as recorded and (b) in
    idle-GPU order.
    - Idle-GPU order: each registration right after its capture, each line_done just before the next line's first
      capture.
    - Same registrations in both; only the arrival order differs.

  | Orin run | Order | Closures | Tree IDs | Edge-only at the end | Wrong merges cross / within | Online vs final, median / p90 |
  |---|---|---|---|---|---|---|
  | 0012 | as recorded | 7 | 258 | 19 | 9.0 / 1.7% | 0.25 / 1.37 m |
  | 0012 | idle-GPU order | 13 | 243 | 0 | 9.2 / 2.8% | 0.05 / 0.10 m |
  | 0012, 2 partners | as recorded | 9 | 236 | 0 | 14.4 / 2.2% | 0.05 / 0.15 m |
  | 0012, 2 partners | idle-GPU order | 11 | 240 | 0 | 10.3 / 1.8% | 0.04 / 0.10 m |
  | 0011 | as recorded | 16 | 299 | 0 | 14.9 / 2.3% | 0.16 / 0.40 m |
  | 0011 | idle-GPU order | 20 | 294 | 0 | 10.4 / 1.9% | 0.11 / 0.30 m |

  - **On time, the Orin's messages give the desktop's closures.** 0012: 13 vs 12. 0011: 20 vs 20, closing the same
    21 pairs of lines. The 0011 cross-line wrong-merge rate also matches: 10.4% vs 10.0%.
  - **Mechanism (0011, passes 0 / 1):**
    - There were 31 accepted registrations, as on the desktop (30), but they reached the mapper up to 13 captures
      late.
    - The periodic check at capture 34 had too few of them. At the end of pass 1 they were all there at once. Their
      offsets drift along the pass, so the largest agreeing cluster held under half (as on 0010) and the passes were
      never tied.
    - On time, the check at 34 accepted 11 of 12. The re-solve then aligned the rest, and the end-of-pass check
      accepted 12 of 19.
    - So the whole-pass majority rule needs evidence that arrives during the pass.
  - **Other costs of late closures:** edge-only trees are left at the end (0012: 18-19 vs 0), and the online map lags
    the final adjustment (0012 p90 1.4 m vs 0.1 m).
  - **Noise in the wrong-merge proxy.** The as-recorded remap does not reproduce the Orin runs exactly (aarch64 vs x86
    floating point). For 0012 with 2 partners, IDs went 248 -> 236 and cross-line wrong merges 8.5% -> 14.4%. So this
    proxy moves by several points between near-identical runs, and 0012's 9.2% vs the desktop's 6.2% is within that
    noise.
  - **2 partners on time are about as good as 4:** on 0012, 240 vs 243 IDs, 11 vs 13 closures, wrong merges 10.3% vs
    9.2%, with half the registrations (227 vs 439).
- **Answer to the user's question (should cross-line registrations wait in a queue?)**
  - The queue loses nothing: every registration is done by the end and no capture is dropped. It keeps up at ~2 s per
    capture.
  - But at the 0.7-1 s intervals of the early passes, the Orin's front-end alone fills the interval. Registrations
    then arrive up to 20-30 s late, and loop closures fail or come late.
  - So the fix is a faster front-end, or closure decisions that do not depend on arrival time, not another queue
    policy.
- **Options (untested):**
  - **Overlap CPU and GPU work:** run the CPU stages in a worker while the GPU detects the next capture.
    - CPU work per mapped capture is ~0.35 s: RANSAC 2 x 82, indices 89, frame E 29, reflectance / align / clean /
      read 65.
    - GPU-side work is ~0.62 s: detection 356, XFeat 118, matching 2 x 74.
    - The CPU is 87-90% idle.
  - **Cheaper RANSAC:** gate matches by the GPS prediction first, to raise the 2-4% inlier share, and take the
    forward-backward check from the forward fit instead of a second RANSAC.
  - **2 cross-line partners** (see above).
  - **Faster GPU settings:** 25 W / MAXN SUPER mode, or FP16 / TensorRT for detection and XFeat matching.
  - **Arrival-independent closures:** decide closures in capture order, judging each registration as the periodic
    checks would have seen it on time.
- **Analysis files (`online_mapper_results_orin/analysis/`):**
  - `orin_analysis.py`: per-pair costs, intervals, utilisation, CPU / GPU load, from the CSVs and tegrastats.
  - `queue_timeline.py`: queue and backlog per stretch of the flight.
  - `reorder.py`: writes the idle-GPU order. It loads `messages.pkl` with a restricted unpickler that allows numpy
    and builtins only.
  - `run_remaps.sh`: the six remaps, with 2 BLAS threads each. Six in parallel with unlimited threads overloaded the
    12-core desktop (load average 67).

### Queue, loop-closure checks and partners after the Orin run (2026-11-24 night, user's questions)

The user asked:
- What runs on the CPU and what on the GPU, and how can the work be parallelised?
- What is actually queued? The consecutive registrations can be queued too: localisation is only for the map, not
  needed in real time as in SLAM.
- Should there be fewer XFeat keypoints, since only a small share of matches is correct?
- Loop closures should be checked at every line change and every 10 s.
- Are 2 cross-line partners enough?

- **CPU vs GPU, per mapped capture on the Orin (median ms, 0012).** Everything runs in one front-end thread.
  - GPU: detection 356 (includes detectron2's own CPU pre- / post-processing); XFeat extraction 118 (3 channels in
    one batch); descriptor matching 74 per pair; turned features of capture b 151 when a pair needs a quarter turn.
  - CPU: TIFF read 10 (replay thread) and parse 6; reflectance 19; undistort + align 15; frame E 29; overlap removal
    16; NDVI / PRI + outlines 89; RANSAC + forward-backward check 82 per pair. Saving the frame JPEG and crown masks
    is also on this thread but not timed.
  - Mapper process (CPU, 2 BLAS threads): association, window solve 20, loop-closure checks (full solves up to
    ~1.5 s), map snapshots 240-300 every 10 captures.
  - Tegrastats: GPU 27-36% busy, CPU 10-13% over the 6 cores. The thread waits on one processor while the other
    idles.
- **What was queued (before this change).**
  - Captures waiting for the front-end (the replay's input queue; the "backlog").
  - Cross-line registrations, FIFO, run only when no capture was waiting.
  - The mapper's message queue.
  - The two consecutive registrations ran inline, before the detection. A registration in progress is never
    interrupted, so a capture can wait up to ~0.3 s behind one.
- **Built: consecutive registrations are queued** (`defer_consecutive`, default on; `frontend.py`).
  - Queue order whenever no capture is waiting: consecutive registrations (capture order), then cross-line ones.
  - A capture's message to the mapper waits in an outbox until its consecutive registrations are done, so messages
    stay in capture order. The mapper code for association is unchanged.
  - Timing fields:
    - `critical_ms` = the capture's own work.
    - `registration_wait_ms` = how long its message waited.
    - `frontend_total` keeps the old meaning (own work + consecutive registrations).
  - The print line shows the queue lengths.
- **Built: loop-closure checks at every line end and every 10 s of capture time, each decided once its evidence is
  in** (`cross_every_s` 10, `mapper.maybe_periodic`; `cross_every` (captures) now 0 = off).
  - Capture messages carry `cross_queued`, the number of cross-line registrations queued for that capture. The check
    at time T runs once a capture at or after T has arrived and every capture before T has received all of its
    registrations.
  - Line ends already worked this way (`line_done`).
  - `calibration.json` gets `periodic_checks` and `line_done_events`. `evaluation.md` has a new section "Registrations
    waiting in the queue": capture-message wait, cross-line delay, and how far past its time each check was decided.
  - With these checks the desktop maps make more closures than with the 10-capture checks: 0012 17 vs 12, 0011 29 vs
    20 (remaps of `lines_*`).
- **Simulation of the Orin's queue** (`online_mapper_results_orin/analysis/sim_queue.py`).
  - Method: one GPU-thread server, the Orin's measured per-stage and per-pair costs and its release times. It writes
    the message stream the mapper would get, which is then remapped (`run_sim_remaps.sh`, results in `sim_remaps/`).
  - Validated against the measured Orin runs, inline policy, simulated / measured:

    | Flight | Done before the next capture | Queue max | Captures late, max |
    |---|---|---|---|
    | 0012 | 44% / 40% | 90 / 90 | 22 / 22 |
    | 0011 | 56% / 56% | 104 / 113 | 27 / 29 |

  - Results, 0012 (0011 in brackets where it differs):

    | Policy | Capture waits before processing, p90 / max | Capture message to the mapper, p90 / max | Cross-line delay p90 | Queue max |
    |---|---|---|---|---|
    | inline, 4 partners (the Orin run) | 3.4 / 5.0 s | 0 | 19.1 s | 90 |
    | queued consecutive, 4 partners | 0.35 / 0.78 s | 8.6 / 10.9 s | 21.6 s | 109 |
    | queued, 2 partners | 0.33 / 0.75 s | 8.6 / 10.9 s | 17.9 s | 68 |
    | queued, 2 partners, RANSAC x0.1 | 0.24 / 0.70 s | 6.5 / 10.1 s | 13.2 s | 63 |
    | queued, 2 partners, RANSAC x0.1, CPU stages overlapped | 0.07 / 0.19 s | 0.62 / 1.4 s | 7.7 s (0011 2.9 s) | 27 |

    - Queuing the consecutive registrations keeps detection, crowns and NDVI / PRI on time. The total work is
      unchanged, so the map lags instead.
    - Even with every CPU stage overlapped, the GPU work (detection 356 + XFeat 118 + 4 x ~74 matching, ~0.77 s per
      mapped capture) exceeds the 0.7-0.8 s intervals of 0012's fast passes. Further gains must come from the GPU:
      25 W mode, FP16 / TensorRT.
  - **Map:** with the evidence-complete checks, every simulated stream gets the idle-order closures (4 partners:
    0012 17 = 17, 0011 29 = 29), whatever the queue delay. Inline and queued-consecutive give identical maps.
    Cross-line wrong merges differ (0012 idle 9.2% vs delayed 13.0%; 0011 11.9 vs 14.8%), but that is within the
    proxy's noise.
- **Fewer XFeat keypoints: no** (`analysis/xfeat_topk_test.py` -> `xfeat_topk_0012.md`; flight 0012's 273
  consecutive and 439 cross-line pairs, recomputed on the saved frames).

  | Keypoints per channel | Consecutive pairs accepted | Cross-line pairs accepted | Inlier share | Matching ms (desktop GPU) | RANSAC ms (desktop CPU) |
  |---|---|---|---|---|---|
  | 8000 | 152 | 194 | 1.7% | 9.3 | 25 |
  | 4096 | 122 | 170 | 2.1% | 3.5 | 11 |
  | 2048 | 107 | 126 | 3.1% | 1.6 | 5 |
  | 1024 | 63 | 77 | 4.8% | 1.2 | 2.6 |

  - The inlier share barely rises with fewer keypoints: most mutual nearest neighbours on canopy are wrong because
    the texture repeats, not because there are too many keypoints.
  - At 1.7% inliers, RANSAC with 5000 iterations stops early: 20,000 iterations accept 162 consecutive pairs instead
    of 152. OpenCV's RANSAC is deterministic (fixed seed), so repeated runs give the same fit.
- **Better match filtering instead** (`analysis/ransac_variants_test.py` -> `ransac_variants_0012.md`; option
  `ransac_gate_cons_m` / `ransac_gate_cross_m` / `ransac_top`, `features.gate_matches`).
  - Method: keep the matches within 6 m (consecutive) / 10 m (cross-line) of the GPS + heading prediction (+ 0.17 x
    the distance from the frame centre), then the 1000 most similar.
  - Offline on 0012: consecutive 168 accepted vs 152, cross-line 197 vs 194, RANSAC 2.4 vs 25 ms. Where both accept,
    the fits differ by a median 0.13 m (p90 0.95 m).
  - About a fifth of the pairs flip between accepted and rejected with any change of method: many registrations sit
    near the acceptance limits.
  - Replays (2 per-line partners, with vs without the gate):

    | Flight | RANSAC ms per pair | Consecutive accepted | Cross-line accepted by the line check | Trees |
    |---|---|---|---|---|
    | 0012 | 30 -> 3 | 160 -> 176 | 74 -> 69 | 257 -> 237 |
    | 0011 | - | 301 -> 292 | 99 -> 71 | 292 -> 297 |
    | Chile | - | 633 -> 625 | 248 -> 223 | 304 -> 331 |

  - Off by default (cross-line mixed). Gating only the consecutive pairs (`--ransac-gate-cons-m 6`) would save
    ~150 ms per capture on the Orin and looks safe, but it was not tested on its own.
- **Are 2 cross-line partners enough?** Remaps of the desktop `lines_*` messages keeping the N nearest partners per
  capture (`online_mapper/results/partners_test/`, `partners_filter.py`), with the new mapper:

  | Flight | Trees, partners 1 / 2 / 3 / 4 | Closures 1 / 2 / 3 / 4 | Pairs of lines tied 1 / 2 / 3 / 4 |
  |---|---|---|---|
  | 0010 | 144 / 91 / 91 / 88 | 0 / 2 / 2 / 2 | 0 / 1 / 1 / 1 |
  | 0011 | 312 / 302 / 274 / 270 | 12 / 20 / 28 / 29 | 7 / 12 / 18 / 22 |
  | 0012 | 278 / 238 / 238 / 237 | 8 / 16 / 16 / 17 | 7 / 9 / 9 / 9 |
  | Chile | 301 / 293 / 303 / 305 | 22 / 27 / 26 / 27 | 6 / 9 / 9 / 9 |

  - 2 suffice on 0010, 0012 and Chile. They do not on 0011 (12 passes 6-19 m apart, one camera heading): 302 vs 270
    trees, 12 vs 22 pairs of lines tied.
  - With the evidence-complete checks, late registrations no longer cost closures. So 4 stays the default, and the
    queue absorbs the cost (the Orin's queue empties 0.8-3 s after the last capture).
- **Per-line partner choice tried and not adopted** (`cross_select per_line`: the nearest capture of each overlapping
  line first).
  - The 4 nearest come mostly from one pass: they cover 47% of the (capture, overlapping line) pairs on 0011, 64% on
    0012, 59% on Chile. One per line covers 77% / 98% / 99% (`partners_test/partner_lines.py`).
  - Replays (`results/queue_{p2,p4}_<F>`, `chile_20_2/queue_*`; `results/run_queue_20261124.sh`): it ties more pairs
    of lines on 0011 (2 partners 18 vs 12, 4 partners 29 vs 22), but the map is not better.
    - 0011 with 4: 294 trees vs 270 nearest.
    - 0012: 257-259 trees with 16-18 edge-only trees left at the end, vs 237-238.
    - Chile: about the same.
  - Registrations to farther passes are accepted less often and spread the evidence thin. Default `nearest`.
- **Parallelisation (proposed, not built).**
  - CPU worker thread(s) for parse / reflectance / align / frame E of the next capture, and for overlap removal, NDVI
    / PRI and RANSAC of the current one.
  - The GPU thread keeps detection, XFeat extraction and matching, with the priority capture > consecutive >
    cross-line.
  - OpenCV, numpy and torch release the GIL during heavy calls, so threads should overlap. If the GIL limits it, move
    the CPU worker into a process (only matches, crown masks and records cross over).
  - Expected (simulation): capture wait p90 0.07 s, map messages ~1 s behind, cross-line p90 3-8 s with 2 partners
    and a cheaper RANSAC.
- **Defaults now:** `defer_consecutive` true, `cross_every_s` 10, `cross_every` 0, `cross_partners` 4,
  `cross_select` nearest, `ransac_gate_*` 0 (off). README and PLAN updated.
- **Real-time desktop replays with these defaults** (`results/queue_final_{0012,0011}SET`,
  `results/run_final_queue_20261124.sh`). Every registration was done before the next capture. Capture messages
  reached the mapper 0.07-0.08 s after the capture's own work (`critical_ms` median 126-129 ms).

  | Flight | Trees (`lines_*`) | Loop closures | Cross-line / within-line wrong merges | Confident |
  |---|---|---|---|---|
  | 0012 | 237 (241) | 17 (12) | 8.4% / 2.5% (6.2 / 3.6%) | 158 |
  | 0011 | 270 (281) | 29 (20) | 12.5% / 2.7% (10.0 / 1.9%) | 185 |

  - These equal the new mapper's remaps of the `lines_*` messages exactly.
  - Periodic checks were decided a median 1.0-1.4 s past their time (p90 5-7 s, max 13 s). A check needs a capture
    at or after its time, so gaps and turns delay it.
  - Tarballs rebuilt; `data/flight_0012SET/reference/desktop_rtx4070/` is now this 0012 replay.
- **Turned features and runtime (user's questions, 2026-11-25; no new runs).**
  - XFeat is not rotation invariant. For a pair with different headings (passes flown the other way, turns), capture
    b is rotated by quarter turns and XFeat runs again on the rotated image: 151 ms on the Orin, once per capture
    and rotation (cached for its partners).
    - Needed for 79% of 0012's cross-line pairs and 11% of its consecutive pairs; 4% on 0011 (one camera heading).
    - Lawnmower missions will pay it on most captures.
  - The queued consecutive registrations do not reduce total work. Per mapped capture the Orin's own work drops
    0.96 -> ~0.65 s, so detection no longer backs up, but the total stays ~1.6 s with 4 partners and the map lags.

### SIFT / ORB instead of XFeat, and skipping turn frames (2026-11-25, user's requests)

- **Built:** two options, both off by default.
  - `features` xfeat | sift | orb: `features.CVMatcher`, OpenCV on the CPU. Settings as `scripts/sift_common.py`:
    8000 keypoints per channel of frame E, CLAHE, ratio test `cv_ratio` 0.75, pooled and de-duplicated.
    Rotation invariant, so no turned features.
  - `localise_off_transect` (default true). False = off-transect captures are skipped entirely: a `skip` message, no
    frame E, features or pose. Consecutive partners must then be on the same line, so the pose graph is cut at line
    changes. The gate's motion check and the 'track' heading use a GPS track that includes skipped captures
    (`FrontEnd.track_pts`).
  - Default behaviour unchanged: new-code replays of 0010 and Chile equal the new mapper's remaps of the `lines_*`
    messages exactly.
- **SIFT / ORB: slower and worse** (`online_mapper/results/features_test/`, `summary.md`).
  - Method: pair test with the mapper's own classes on the recorded 0012 / 0011 pairs, then each kind's
    registrations substituted into the recorded runs and remapped.

  | Desktop | XFeat (GPU) | SIFT (CPU, 6 threads) | ORB (CPU, 6 threads) |
  |---|---|---|---|
  | Features per capture | 14-16 ms | 338 ms | 146-155 ms |
  | Matching per pair | 9-10 ms | 441-443 ms | 282-303 ms |
  | RANSAC per pair | 20-25 ms | 1 ms | 1 ms |
  | Consecutive accepted, 0012 / 0011 | 152 / 290 | 102 / 203 | 70 / 173 |
  | Cross-line accepted, 0012 / 0011 | 194 / 309 | 109 / 241 | 88 / 226 |
  | Trees, 0012 / 0011 | 232 / 281 | 256 / 303 | 271 / 301 |
  | Loop closures, 0012 / 0011 | 17 / 27 | 12 / 18 | 8 / 23 |

  - Orin estimate (CPU ~3x the desktop's), per mapped capture with 6 pairs:
    - SIFT ~9 s, ORB ~6 s, all on the CPU;
    - XFeat ~1.2 s measured, of which ~0.6 s on the GPU.
  - The cost is brute-force matching of 24,000 keypoints per capture. Making them fast enough would need GPS-guided
    matching, fewer keypoints and CPU workers in parallel with detection, and fewer keypoints lose registrations
    again.
- **Skipping turn frames: worse maps** (`online_mapper/results/turn_test/summary.md`; real-time replays
  `results/skip_<F>`, `chile_20_2/skip`, `results/run_skip_20261125.sh`).
  - Turn-frame registrations are less reliable, as the user expected:
    - 0012 consecutive pairs with a turn frame are accepted 42% of the time vs 65% on transect;
    - accepted ones deviate more from the prediction (rotation 1.45 vs 0.64 deg, scale 4.0 vs 1.8%).
  - But skipping them costs 17-37% of the loop closures and pairs of lines tied (Chile 5 vs 9), and 6-10% more trees
    on 0011 / 0012.

    | Flight | Trees, localise / skip | Loop closures | Cross-line wrong merges |
    |---|---|---|---|
    | 0010 | 88 / 86 | 2 / 2 | 13.0 / 18.9% |
    | 0011 | 270 / 286 | 29 / 24 | 12.5 / 12.3% |
    | 0012 | 237 / 260 (17 edge-only left) | 17 / 11 | 8.4 / 14.9% |
    | Chile | 305 / 302 | 27 / 19 | 12.4 / 19.3% |

  - Keeping turn frames in the chain but dropping only their cross-line registrations (remap, `drop_turn_cross.py`)
    is almost as bad: 0011 302 trees, Chile 5 pairs of lines tied.
  - Turn frames see the ground between neighbouring passes and bridge them. The registration checks already reject
    most of their bad matches.
  - Skipping would save ~41 s of the 205 s the Orin's GPU thread was busy on 0012 (20%).
  - Default kept: turn frames are localised.
- Tarballs rebuilt with both options (defaults unchanged; log `online_mapper/results/make_tar_20261125.log`).

### Current version vs the lines version, and XFeat on the CPU (2026-11-25, user's questions)

Files: `online_mapper/results/accuracy_check/` (`summary.md`, `pose_eval.py`, `mosaic_ids.py` (now via
`Mapper.handle`, `CFG` env overrides), `xfeat_cpu_timing.py`).

- **Accuracy: the same within noise.** Current = queued consecutive registrations + 10 s evidence-complete checks.
  - Capture positions vs Pix4D on 0011: median / p90 3.04 / 9.06 m vs 2.85 / 9.07 m; pass offset 1.80 vs 1.77 m.
  - The consecutive-motion p90 rose 4.93 -> 9.64 m, but only two captures at the end of line 6 changed (0139 / 0140:
    7.9 / 10.0 m vs 1.3 / 2.0 m). Errors > 5 m: 12 vs 10 of 100.
  - 0010: 3.74 / 11.02 m vs 4.05 / 13.02 m.
  - Tree IDs vs the mosaic crowns (0011), current vs lines; noise floor 15-17%:
    - cross-pass same-ID pairs on different crowns 35.0 vs 32.8% (24.2 vs 23.1% near nadir);
    - IDs per crown 2.26 vs 2.17 (1.74 vs 1.78 near nadir).
  - Trees, current vs lines: 0011 270 vs 281, 0012 237 vs 241, Chile 305 vs 301. 0010 88 vs 144: it now makes 2
    closures, so its edge-only trees are removed.
  - The extra closures (0012 17 vs 12, 0011 29 vs 20) bring slightly more merges: 1-2 points against the mosaic, 2-2.5
    on the label-free proxy.
- **Runtime per capture:** no saving in total work.
  - Desktop: own work 129 ms (registrations run later) vs 193 ms inline; total the same.
  - Orin (simulation from measured stage times): own work 0.96 -> ~0.65 s per mapped capture (-32%). A capture's
    maximum wait before processing drops 5.0 -> 0.8 s. The GPU thread is still ~75% busy, and map messages lag up to
    ~11 s.
- **XFeat on the CPU: ~10x slower than on the Orin's GPU** (desktop, 6 threads):

  | Variant | Desktop CPU, per capture / per pair | Desktop GPU | Orin CPU estimate | Orin GPU (measured) |
  |---|---|---|---|---|
  | E3, 8000 keypoints | 368 / 526 ms | 15 / 10 ms | ~1.1 / ~1.6 s | 118 / 74 ms |
  | Grey, 8000 keypoints | 156 / 145 ms | - | - | - |

  It would not usefully relieve the GPU.

## TRAIL: the final package (2026-11-25, user's request)

`../TRAIL` is the final, standalone version: only the parts that were used.
- **Contents:** labelling, training, XFeat, the mapping pipeline with replay and video, the composite image sets, and
  the Pix4D mosaic as ground truth.
- **No flags:** every setting is on one YAML page, `TRAIL/config.yaml`; commands are `python -m trail <command> [-c page]`.
- **Docs:** `TRAIL/README.md` (layout, workflow, each piece) and `TRAIL/docs/results.md` (key results and the
  reproduction checks).
- **Build:** I wrote calibrate, images, bundle, config, the mapping port and the docs; two subagents ported
  labelling / training and the ground truth. The detailed checks are in `docs/results.md`.

- **Renamed:**
  - frame E -> **RGB composite** (`rgb`); E5 -> **5-band composite** (`ms5`, comparison study only);
  - R2b E -> model **`trail_rgb`**; R3 on E5 -> **`trail_ms5`**;
  - `online_mapper/treemap` -> `trail/mapping` + `trail/core`; `fit_external_flight.py` -> `trail calibrate`;
    `make_band_combos.py` / `make_e5_frames.py` -> `trail images`;
  - `score_test.py` + `tune_threshold.py` + `paired_test.py` -> `trail evaluate`; `train_frames.py` -> `trail train`;
  - `frames_zeroshot.py` -> `trail preannotate`; `make_label_package.py` + `make_label_images.py` -> `trail label-package`;
    `label_audit.py` -> `trail label-audit`; `predict_frames.py` -> `trail predict`;
  - `mosaic_crowns.py` / `register_to_mosaic.py` / the scratch `pose_eval.py` + `mosaic_ids.py` + `figure_map_on_mosaic.py`
    -> `trail mosaic-crowns` / `register-mosaic` / `compare-mosaic`;
  - `make_online_mapper.py` -> `trail bundle` + `scripts/run_jetson.sh`.
- **Dropped:**
  - inputs A-D, F-H;
  - YOLO, R1 (scratch), R4 (distillation), R5 (two-branch);
  - SIFT / ORB (`CVMatcher`, `sift_*`, `geotransform_*`), the crown-and-GPS tracker;
  - the offline baselines in the mapper evaluation;
  - jetson_bench, ODM / patch figures, OpenDroneMap;
  - `compare_mosaic.py`'s own mosaics, fragment-absorption checks in compare-mosaic.
  - The mapper's `absorb` and `cross_select` options stay (off / nearest, documented as tested).
- **Data:**
  - `TRAIL/data` holds hard links: the raw image set (`flights/<F>/raw`: the 424 manifest captures, 5 bands),
    reference crowns, labels, the mosaic. So TRAIL survives the deletion of this folder.
  - Never edit those files in place: an in-place edit changes both copies; replace them with new files instead.
  - `data/images/{rgb,ms5}` is TRAIL's own output: `trail images` on the raw set, bit-identical to `frames/E` and
    `frames/E5` (all 424 frames, 0 differing pixels; user's request: raw set -> preprocessing -> training).
    - It needs the original scripts' arithmetic (`precise=True` in `trail/core/radiometry.py`: float64 radiance,
      float remap tables, exact sRGB) and the full float32 composite constants. The stored ones were rounded to 4
      decimals; recomputed by importing `make_e5_frames.py` (its writes are under `__main__`) and written into
      `model.json` and every `meta.json`.
    - The online path (fixed-point tables, sRGB lookup table) stays within 1 level on ~7% of the values. Images made
      with it moved trail_rgb's validation-chosen threshold 0.75 -> 0.70 (F1 0.831 vs 0.838), hence the exact path.
- **Config page:**
  - Each command's section is merged over its module's `SECTION_DEFAULTS`; `config.yaml` writes every key at its
    default with a comment.
  - Unknown keys are an error, with the closest name suggested, in sections, `paths`, `mapping` and every
    `flight_settings` entry.
  - Relative paths are relative to the TRAIL folder.
  - Example pages are in `configs/examples/`.
- **Calibration scope (user's question, 2026-11-25; all in `trail calibrate`):**
  - Per camera: band roles, lens undistortion + band alignment (the three flights' separate fits agree within
    0.1-1.4 px), composite constants (`model` for ours, `match` for another camera).
  - Per installation: the camera-vs-DLS heading offset (ours -6.6 to -8.0 deg, Chile -176 deg). It probably also
    holds the local magnetic declination (~-10 deg in southern Ontario); unverified, check at a distant site.
  - Per site: the canopy plane (scale), valid at any flight altitude.
  - Per flight, automatic: running DLS median, GPS lag (mapper), per-capture scale, TIFF radiometry. Before each live
    flight: the mission's `transect_yaw`. Recommended: a reflectance panel (not in the pipeline).
  - Chile (standard RedEdge) has its own calibration in `online_mapper/results/chile_20_2/calib` (not in TRAIL; not
    yet rerun with `trail calibrate`).
- **Behaviour changes vs the old scripts:**
  - The replay reads only the band files the pipeline uses (528 / 570 / 645 / 900 nm roles); the capture clock is
    the mean over those, and the transect bearing reads one fixed file per capture (see "Why the first TRAIL replays
    differed").
  - `register-mosaic` takes GPS poses from the raw tags + camera.json, so flight and run mode give identical
    registrations.
  - `compare-mosaic` reads the run's `history.pkl` instead of remapping (same numbers).
  - `train` keeps only the best checkpoint, picks the threshold on validation and writes `model.json`.
  - `predict` defaults to 1000 proposals, as the evaluation.
  - The `calibrate` heading / scale fit picks capture pairs by GPS distance (`baselines_m` [5, 10], no turns), not
    fixed capture lags: on 0012 the old lags 3 / 6 gave 2 pairs, the new rule 91.
- **Checks** (TRAIL vs the original; full table in `TRAIL/docs/results.md`):
  - images (bit-identical), evaluate (on those images), predict, preannotate, label-package, mosaic-crowns and the
    compare-mosaic of the old runs reproduce exactly. `remap` of the old runs' messages gives the old maps exactly.
  - One retraining: AP50 0.872, mask AP 0.459, F1 0.837. AP50 and F1 are inside the old seed spread, mask AP 0.004
    below it.
  - A replay at `speed: 0` is not equivalent to real time: all closures are decided at the end (0011: 260 trees,
    20% proxy).
- **Why the first TRAIL replays differed (user's question, 2026-11-25)** (0011: 275 trees vs 270; 0012: 235 / 16
  closures vs 237 / 17).
  - Crowns and registrations were identical, and the 0011 message order too. So the cause was a mapper input, not
    the code.
  - **Capture times:** a capture's time is the mean DLS `TimeStamp` over its band files, which differ by up to 60 ms
    within a capture. TRAIL's raw folders have 5 band files, the online_mapper data had 4 (no `_4`). Every time
    moved by a few ms, which changes GPS velocities / the lag solve, step weights and 10 s check times; a few
    associations near their thresholds flipped.
  - 0012 also shared the GPU with a training run: registrations arrived later (69% before the next capture).
  - The old 0011 run's GPS lag is -0.50 s, as TRAIL's; the -0.59 s quoted at first was from an older run.
  - **Fixed** (replay reads only the pipeline's bands). With the GPU free, both replays then reproduced the old maps
    exactly (0011 270 / 29 / 185 / 12.5% / 2.7%; 0012 237 / 17 / 158 / 8.4% / 2.5%).
- **Sensitivity of the map (found with the full-precision constants).** They change 0.04% of the online composite's
  values by 1 level. That changed:
  - crown scores in 75-84% of captures (up to 0.035);
  - inlier counts in 93-95% of registrations, and the accept / reject decision of 9% (0011) / 15% (0012) of them.
  - Final TRAIL replays: 0011 281 IDs, 27 closures, 188 confident, 11.3% / 2.4%, GPS lag -0.56 s; vs the mosaic
    2.78 / 9.02 m, passes 1.92 m apart, 32.4%, 2.19 IDs per crown. 0012: 235 IDs, 15 closures, 158 confident,
    13.5% / 3.4%.
  - So map metrics carry run-to-run noise of ~4% in tree IDs, ~2 closures, up to 5 points on the label-free proxy and
    ~2-3 points against the mosaic. Compare mapper variants with `remap` on the same messages.
  - register-mosaic is as sensitive: 129 / 15 captures registered (130 / 18) although its frame composites are now
    identical to the old ones (the rendered mosaic view and the GPS poses from raw tags still differ slightly).
- **Results in `TRAIL/results/`:**
  - `evaluation/` (the three models + the retrain);
  - `replay_0012SET/`, `replay_0011SET/` (with videos), `groundtruth/` (TRAIL's own mosaic crowns and registrations,
    the 0011 comparison);
  - `remap_old_messages_{0011,0012}SET/` (TRAIL's mapper on the old runs' messages);
  - `training/trail_rgb_retrain/`, `label_audit/`, and the log `checks_final.log`.
- **Not touched:** this folder. Its scripts and results stay as the history; nothing here was moved or deleted.

## Open work

- Crown IDs across frames (step 7) not reliable yet: draft in `geotransform/` (see "Geotransform and crown IDs on
  flight 0012" for the findings and next steps). Points of interest are not built.
  - A single-frame geotransform (step 6) exists in `neural_micasense_analyser.py` (`build_geo`), with nominal focal
    length, image-centre principal point and no mount yaw offset.
  - `scripts/geotransform_track.py` has the calibrated version (`K_new`, principal point, yaw offset -7.6 deg,
    2.64 cm/px).
- `jetson_bench_init/` (R0 on E, R2b E, R4 on D) was never run on the Jetson; `jetson_bench_e/` (done 2026-11-12)
  covers R0 and R2b E, so only R4 on D is unmeasured there.
- Check the 528 / 570 nm calibration before using absolute PRI (see Data).
- R2b (input E) is the current model but not yet onboard: add an E network-input kind to
  `neural_micasense_analyser.py` (constants from `frames/band_combos.json`: gains 20.58 / 2.115 / 3.296 for 528 / 570 /
  645 nm, white point 1.492; sRGB through a 4096-entry lookup table, 11 ms vs 76 ms exact on the desktop CPU, within 1
  level), put R2b's weights + config + `network_input` in the bundle's `meta.json`, check 300 vs 1000 proposals for
  R2b, rebuild the bundle and time it on the Jetson. (Seeds: done, see "Initial-results report".)
- To test NIR where it should matter, label more dead / stressed crowns (possibly a "dead" class) and compare R2 vs R3.
- Label audit (test: done, 21 crowns chosen by the user, `label_package/test/labels_coco_audited.json`): audit the validation labels the same way, then re-choose the operating threshold (likely ~0.6-0.7; keeps dark crowns).
- Online tree mapper prototype (`online_mapper/`, 2026-11-23): validate IDs on hand-linked sequences and estimate
  yaw offset / canopy height / GPS lag online.
  - Orin runs done (2026-11-24, "Online mapper on the Orin Nano"). The front-end takes 0.96 s per mapped capture,
    which is too slow for 0.7-1 s capture intervals: registrations arrive late and loop closures are missed.
  - Done 2026-11-24 night (see "Queue, loop-closure checks and partners after the Orin run"):
    - consecutive registrations queued;
    - loop-closure checks at every line end and every 10 s, each waiting for its evidence (the simulation shows the
      Orin then gets the idle-order closures);
    - gated RANSAC as an option.
  - Next:
    - Rerun on the Orin with the new tarball (also `--ransac-gate-cons-m 6`).
    - Overlap the CPU stages with the GPU in worker threads.
    - Cut GPU time per capture below ~0.7 s for 0.7-0.9 s intervals: 25 W mode, FP16 / TensorRT.
  - Tree confidence (2026-11-24) flags fragments. Online absorption is built but off by default since 2026-11-24
    evening (it raised wrong merges on every flight; with pass lines badly on 0012). Not built yet:
    - detach sightings more than one crown radius from their tree at the end, then re-solve;
    - publish / send points of interest only for confident trees.
  - Loop-closure trigger (2026-11-24): resolved by making lines = passes (closure check once per pass, when its
    registrations are done). The periodic check became every 10 s of capture time, decided once its evidence is in
    (2026-11-24 night). Online transect-bearing estimate not built (the
    replay reads the whole flight's yaws first).
- Online tree map + video (user, 2026-11-13; method: "Tree identification across frames"): capture thread, front-end thread (detection + pose from GPS / yaw +
  mount offset + tree-height scale, crown-pattern registration to the map, IoU association, append to a sighting log),
  map back-end as a separate process (2D tree adjustment: per-capture pose, tree positions, yaw offset, GPS lag, scale;
  merge duplicates; publish versioned maps). Offline: the same adjustment over the whole log, then a fly-by video of
  flight 0011 (inside the Pix4D mosaic, `../detectree2/datasets/Mosaic`: UTM 17N, 3.3 cm/px, covers 0010 / 0011 only).
- R3 on E5 was not run on the Jetson; its network and input are R4's (measured: 0.53 s per capture at 300 proposals).
- YOLO augmentation better suited to nadir multispectral frames (untested): `degrees=180`, `flipud=0.5`, `hsv_h=0`.

## Pitfalls already hit

- detectree2 freezes stem + res2 + res3 by default (`backbone_freeze=3`), so 680/900 nm first-layer weights never
  train; `train_frames.py` passes 0. The old `train/D` run still has random weights for those bands.
- 8-bit 5-band arrays crash detectron2's resize (PIL); pass float32. detectree2's `predict_on_data` does not, and
  it ignores `.tif` files when `.png` files share the folder.
- detectree2's 5-band setup (`imgmode="ms"`) repeats ImageNet's B / G pixel means (std 1) for bands 4-5; R3 and R4
  kept them (training-frame 680 / 900 nm means are ~60 / ~124); `train_frames.py` sets data statistics only for
  `scratch` (all bands) and `--arch=two-branch` (bands 4-5).
- A detectree2 config dump cannot be merged into `get_cfg()` (MIN_SIZE_TRAIN int vs tuple, extra keys); build it with
  `CfgNode(CfgNode.load_yaml_with_base(path))`.
- detectree2's evaluator writes `./eval` in the working directory: start training from `train_manual/` (parallel runs
  each from their own directory, as `run_R2b.sh` does with `train_manual/cwd_<run>/`).
- Three Mask R-CNN trainings in parallel do not fit the 12 GB RTX 4070 (out of memory in the full-size validation-loss
  pass); two may, one is safe.
- Runs in `train/` and `yolo_runs/` were trained and scored on zero-shot pseudo-labels, not hand labels: superseded
  (except `yolo_runs/Y1_manual_A`, `Y2a_pseudo_A`, `Y2_manual_A`, which are Y1 / Y2).
- CVAT's default image quality is 70 (JPEG); label tasks were created at 100.
- `score_test.py` overlays fall back to the dark `frames/A` when there is no `images/` folder next to the labels file.
- This account's global Ultralytics settings (`~/.config/Ultralytics/settings.json`) point `runs_dir` and
  `weights_dir` into an unrelated project (`~/Source/realsense_camera_object_localization`), which must not be
  modified. Our early YOLO runs wrote `runs/` and `weights/yolo26n.pt` there; both were removed on 2026-11-06 and its
  git status is clean. Every script that imports Ultralytics now defaults `YOLO_CONFIG_DIR` to `<repo>/.ultralytics`
  (runs and weights under `yolo_runs/`), and `yolo_train.py` uses absolute project paths. Never change the global
  settings file: it belongs to that project's user. With 16 training frames a YOLO epoch is 2 iterations: give it
  hundreds of epochs.
- Do not edit a runner script while bash is executing it: bash reads the file as it goes, so an edit shifts its read
  position (2026-11-24: the final "ALL DONE" line of `run_lag_edge_20261124.sh` was skipped after its summary block
  was edited mid-run; the steps themselves had finished).
- MicaSense EXIF capture times resolve to 1 s (SubSecTime is a counter, not a fraction), so sorting captures by time
  alone leaves ties in file-system order and swaps neighbours (4-13 pairs per flight); sort by (time, capture number).
  For sub-second times use XMP-DLS `TimeStamp` (ms since boot; `treemap/tiff.py` `CaptureClock`; see "Capture
  timing and a GPS lag"). On the Chile flight
  the camera behaves as hard-mounted: image motion between consecutive captures (~2.5 m apart) is dominated by pitch /
  roll jitter, so do not infer the flight direction from one registration.
