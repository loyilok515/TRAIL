# Configuration pages

Each page holds only what differs from the defaults (the values written in `config.yaml`); a key it leaves out takes
the default. `flight_settings` are not inherited from `config.yaml`, so replay pages repeat their flight's entry.
Run from the TRAIL folder: `python -m trail <command> -c configs/<page>.yaml`. `notebooks/results.ipynb` runs them in
order to make `results/`.

| Page | Commands | Writes |
|---|---|---|
| `evaluate_models.yaml` | `evaluate` | `results/detection/evaluation/{trail_rgb, trail_ms5, pretrained}/` |
| `evaluate_pipeline_input.yaml` | `evaluate` | `results/detection/evaluation/trail_rgb_871x640/` |
| (config.yaml) | `results-detection` | `results/detection/comparison/` |
| `replay_0011SET.yaml` | `replay`, `video`, `mosaic`, `runtime`, `remap` | `results/mapping/0011SET/` |
| `replay_0010SET.yaml` | `replay`, `mosaic`, `runtime` | `results/mapping/0010SET/` |
| (config.yaml) | `results-mapping` | `results/mapping/{0011SET, 0010SET}/mosaic_comparison/`, `mosaic/`, `summary.md` |
| `replay_0012SET.yaml` | `replay` | `results/mapping/0012SET/` (no Pix4D mosaic for 0012) |
| `smoke.yaml` | `replay` | `results/smoke/`: installation check, 30 captures |
| `remap_settings.yaml` | `remap` | the mapper alone on the 0011 replay with other settings |
| `tiled.yaml` | `replay` | TEST ONLY: 0011 repeated 4 times side by side (968 captures), growth with the field |
| `train_rgb.yaml`, `train_ms5.yaml` | `train`, `evaluate` | the detectors trained again (unseeded) |
| `predict_reference.yaml` | `predict` | a flight's reference crowns (`data/flights/<flight>/reference`) |
| `images_both.yaml` | `images` | both composite image sets again, into `results/images` |
| `groundtruth_rebuild.yaml` | `mosaic-crowns`, `register-mosaic`, `compare-mosaic` | the ground truth from the Pix4D mosaic again |
| `labelling.yaml` | `preannotate`, `label-package` | a labelling package for a new site |
| `new_flight.yaml` | `calibrate`, `replay`, `video` | a new flight from the same camera |
