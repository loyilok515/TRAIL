"""TRAIL command line: python -m trail <command> [-c config.yaml]

Every setting comes from the configuration page (config.yaml in the TRAIL folder unless -c gives another one; pages
for every run of the results are in configs/); there are no per-setting flags. Commands, in workflow order:

  calibrate          new flight: altitude gate, band alignment, composite constants, heading offset and scale
  images             composite image sets (RGB composite; 5-band composite for the comparison study) + manifest
  preannotate        pretrained model -> COCO pre-annotations for labelling
  label-package      pick frames, write display images and a COCO file for CVAT
  train              fine-tune Mask R-CNN on the labelled composites
  evaluate           score a model on the test labels (threshold chosen on validation, paired bootstrap); also on
                     the pipeline's own input (test frames rebuilt from the raw captures at the pipeline's size)
  predict            a model's crowns on every capture of a flight (reference crowns for the replay)
  replay             the onboard pipeline on a flight's raw captures (real time or as fast as possible): live 3D map
  remap              only the mapper, on a replay's saved messages and matches (try mapper settings)
  evaluate-map       rewrite a run's evaluation.md
  runtime            a run's runtime per process and backlogs (runtime.md; also written at the end of every replay)
  video              live-mapping video of a run
  mosaic             the mosaic of a run from its final poses, drawn after the flight (evaluation only)
  mosaic-crowns      ground truth: the Pix4D orthomosaic rendered as an RGB composite, crowns on it
  register-mosaic    ground truth: each capture registered to the mosaic -> reference poses
  compare-mosaic     a run vs the mosaic: pose errors, tree IDs vs mosaic crowns, figure
  results-detection  results/detection: every detector run side by side, overlays on the frame where they differ most
  results-mapping    results/mapping: the replays of 0011 / 0010 against the Pix4D mosaic, mosaics, summary
  bundle             code-only tarball for the Jetson test (+ the data manifest its preflight checks)
  preflight          check the installation, the GPU and the flight data before a replay (Jetson)
"""
import argparse
import importlib
import sys

COMMANDS = {
    "calibrate": "trail.data.calibrate:run",
    "images": "trail.data.images:run",
    "preannotate": "trail.labelling.preannotate:run",
    "label-package": "trail.labelling.package:run",
    "train": "trail.training.train:run",
    "evaluate": "trail.training.evaluate:run",
    "predict": "trail.training.predict:run",
    "replay": "trail.mapping.run:replay",
    "remap": "trail.mapping.run:remap",
    "evaluate-map": "trail.mapping.run:evaluate_map",
    "runtime": "trail.mapping.runtime:run",
    "video": "trail.mapping.run:video",
    "mosaic": "trail.mapping.mosaic:run",
    "mosaic-crowns": "trail.groundtruth.mosaic:run",
    "register-mosaic": "trail.groundtruth.register:run",
    "compare-mosaic": "trail.groundtruth.compare:run",
    "results-detection": "trail.results.detection:run",
    "results-mapping": "trail.results.mapping:run",
    "bundle": "trail.bundle:run",
    "preflight": "trail.bundle:preflight",
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m trail", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS))
    ap.add_argument("-c", "--config", default=None, help="configuration page (default: config.yaml in the TRAIL folder)")
    args = ap.parse_args(argv)
    if args.command in ("remap", "video"):
        # the mapper with the live mapper process's BLAS threads (replay.mapper_threads, 2), set before numpy loads:
        # then a remap on the machine that made the run gives its map and poses bit for bit
        import os
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "2")
    from .config import load
    cfg = load(args.config)
    mod, fn = COMMANDS[args.command].split(":")
    r = getattr(importlib.import_module(mod), fn)(cfg)
    return r if isinstance(r, int) else 0  # commands return their result (a folder, a dict) or an exit code


if __name__ == "__main__":
    sys.exit(main())
