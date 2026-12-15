# Jetson test: the TRAIL package (live 3D mapping) on flight 0011SET

This tarball (`trail_<date>_code.tar.gz`, made by `python -m trail bundle`) tests **the TRAIL package itself** on the
Orin: flight 0011SET replayed in real time. The pipeline is the scalable live 3D version that was tested on
2026-11-30 (`trail_live3d_v2_code.tar.gz`). It now sits in TRAIL, and the 2D mapper is gone. So this run should
repeat that one's numbers within run-to-run noise (step 7).

**Code and pages only (a few MB):** the flight (raw captures, calibration, reference crowns) and the model have not
changed since the 2026-11-25 tarball. Copy them from an earlier extraction (step 2).

**Time: about 15 minutes in all:**

| Step | Time |
|---|---|
| Copy the flight and model (`cp`; `ln -s` is instant) | ~1-2 min |
| Preflight (checksums) and smoke test | ~2-3 min |
| The test: 0011SET in real time (435 s of captures, start-up, final map, evaluation, runtime analysis) | ~10 min |
| Results folder and zip | ~1 min |

## Earlier tarballs

| Tarball | Built | What it tested | Results |
|---|---|---|---|
| `jetson_bench.tar.gz`, `jetson_bench_init.tar.gz`, `jetson_bench_e.tar.gz` | 2026-11-10 to 11-12 | crown detection per model (timing, same crowns as the desktop) | deleted 2026-12-14; numbers in `docs/research_history.md` |
| `online_mapper.tar.gz` + `online_mapper_flights_0010_0011.tar.gz` | 2026-11-25 | TRAIL's 2D mapper in real time | deleted 2026-12-14; numbers in `docs/research_history.md` |
| `trail_live3d_0011SET_0010SET.tar.gz` | 2026-11-25 | live 3D, first version; code, raw captures and model (2.3 GB) | `backup/2026-11-30/mapping_tests/out_jetson/` |
| `trail_live3d_v2_code.tar.gz` | 2026-11-30 | live 3D, scalable version (research code), 0011SET; code only | `backup/2026-11-30/mapping_tests/out_jetson_v2/`, `docs/jetson_live3d.md` (last section) |
| **`trail_<date>_code.tar.gz`** | `BUILD_INFO.json` | **the TRAIL package**, the same pipeline, 0011SET; code only | this test |

What changed from `trail_live3d_v2_code.tar.gz`: only where the code lives and how it is run.
- **One command line:** `python -m trail replay -c configs/replay_0011SET.yaml` (was `mapping_tests/live3d/run_live3d.py`).
- **One settings section:** `mapping` in `config.yaml` holds the scalability switches and the 3D mapper's settings
  (was the page's `live3d` section).
- **Same map:** the mapper is one class now. On the desktop it gives the research version's map exactly (every tree
  and pose, both settings).

## 1. Before you start

- **Power mode:** 15 W, as in every earlier run. `sudo nvpmodel -q` shows it; `board.txt` records it.
- **Free memory:** close what you can, since the Orin's 8 GB is shared by CPU and GPU. A development session (VS Code
  server, Claude Code) held ~1.7 GB on Nov 30.
- **Disk:** ~0.4 GB with `ln -s` in step 2, ~3 GB with `cp`.
- **Python:** the same venv as on Nov 30, `/home/orin3/venvs/jetson_bench` (JetPack 6, NVIDIA's torch 2.8 with CUDA,
  detectron2, pycocotools, opencv-python >= 4.5, numpy, PyYAML). Nothing new to install.

## 2. Extract, then copy the flight and model

Extract into a **new folder**, so the earlier extractions and their results stay as they are:

```bash
NEW=/home/orin3/sif_ws/src/trail_pkg        # any new folder
OLD=/home/orin3/sif_ws/src/TRAIL             # the 2026-11-25 tarball's extraction (it holds the flight and model)
mkdir -p $NEW && tar xzf trail_<date>_code.tar.gz -C $NEW
cd $NEW/TRAIL
mkdir -p data/flights models
cp -r $OLD/data/flights/0011SET data/flights/      # raw/, calib/, reference/  (or: ln -s $OLD/data/flights/0011SET data/flights/)
cp -r $OLD/models/trail_rgb models/
```

`scripts/EXPECTED_DATA.json` lists what must be there. The preflight checks:
- 968 raw TIFFs (bands 1, 2, 3, 5), by count and size;
- the flight's `calib/` and `reference/` files, by checksum;
- the model's files, with the checksum of `model.pth`.

## 3. The environment (torch)

On Nov 30, another venv's torch on `LD_LIBRARY_PATH` broke this venv's torch 2.8: `torch._C has no attribute
AcceleratorError`. ROS's `PYTHONPATH` can also put its own numpy / cv2 first. **`scripts/run_jetson.sh` fixes both
for its own run** (it prints what it dropped; `KEEP_ENV=1` turns that off). For the commands you type yourself below,
export the same first:

```bash
export PY=/home/orin3/venvs/jetson_bench/bin/python
unset PYTHONPATH
export LD_LIBRARY_PATH=$(printf '%s' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v '/torch/lib' | grep -v '^$' | paste -sd: -)
"$PY" -c "import torch; print(torch.__version__, torch.__file__, torch.cuda.is_available())"   # 2.8.0 ... True
```

## 4. Preflight and smoke test (~2-3 min)

```bash
"$PY" -m trail preflight                       # packages, torch location, CUDA, data and model: "preflight ok"
"$PY" -m trail replay -c configs/smoke.yaml    # 30 captures as fast as possible -> results/smoke
```

The smoke test checks the installation only; its timing means nothing. It should:
- print `image size 871 x 640` and `front-end done (15 keyframes of 30 captures)`;
- end with `done:`.

## 5. The test: flight 0011SET in real time (~10 min)

```bash
PY=$PY bash scripts/run_jetson.sh
```

The script runs, in order:
- the environment clean-up and the preflight;
- the replay (`configs/replay_0011SET.yaml`), with tegrastats logged every 0.5 s;
- the runtime analysis, again with the complete tegrastats log.

The run's folder is `results/mapping/0011SET/`:
- `runtime/runtime.md`: the summary;
- `log.txt`, `mapper.log`, `tegrastats.log`, `board.txt`;
- the map: `trees.csv`, `map_final.png`, `evaluation.md`, ...

## 6. Results folder and zip (made by the script)

At the end, `run_jetson.sh` makes a **results folder** in the TRAIL folder and **zips it**:

```
results_jetson_<date>/
  0011SET/                   the run (without calib_scaled/, reference_scaled/: made again from the calibration)
results_jetson_<date>.zip    ~120 MB: send this back
```

It prints `send back: .../results_jetson_<date>.zip`.
- `SMALL=1 PY=$PY bash scripts/run_jetson.sh` leaves out `matches.pkl` and `frames/`: ~15 MB, with the summaries,
  logs and map. The full zip also lets the desktop rerun the mapper (`trail remap`) and draw the mosaic and video.
- **By hand** (e.g. after an interrupted script):

  ```bash
  "$PY" -m trail.bundle pack results_jetson_$(date +%Y%m%d) results/mapping/0011SET     # add --small for ~15 MB
  ```

## 7. What to look at (`runtime/runtime.md`)

The same pipeline ran on Nov 30. This run should match it within run-to-run noise:

| 0011SET on the Orin | Nov 30, research code (`trail_live3d_v2_code`) | Expected now |
|---|---|---|
| Front-end main thread busy: flight / passes / busiest 10 s | 41% / 47% / 93% | about the same |
| Mapper busy: flight / busiest 10 s | 14% / 29% | about the same |
| Transitions where every queue emptied | 12 of 12 | 12 of 12 |
| Latency median / p90 / max | 0.96 / 1.25 / 2.04 s | about the same |
| Loop-closure checks with an adjustment; time at the end | 11; 1.5-1.65 s | about the same |
| Peak memory: front-end / mapper | 1.75 / 0.13 GB | about the same |
| Tree IDs; pass offset against Pix4D (desktop, after the run) | 252; 1.60 m | close (the closure decisions vary) |

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch._C has no attribute AcceleratorError`, or torch fails to import | another torch on `LD_LIBRARY_PATH`: step 3 |
| preflight: `MISMATCH` / `MISSING or different` under "data and model" | the copy of step 2 is incomplete, or from another source (the files must be those of the 2026-11-25 tarball) |
| `the mapper process ended` | the front-end stops on purpose; the reason is in `results/mapping/0011SET/mapper.log` |
| swap in use, or the run slows down | other programs holding RAM (step 1) |
