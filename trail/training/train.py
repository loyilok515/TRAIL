"""train: fine-tune a Mask R-CNN crown model on the labelled composites (config section `train`).

Starts from a detectree2 model (default models/pretrained/250312_flexi.pth: ImageNet ResNet-101 -> COCO Mask R-CNN
R-101 FPN 3x -> RGB tree crowns in tropical and urban forest) and fine-tunes it with one recipe (the final model
trail_rgb was trained this way):
- labels: COCO crown polygons (default data/labels/trainval.json, 27 frames) split by frame name with split.json
  (`train` 16 frames, `val` 11 frames: the western 25% of flights 0010 / 0011, with a 30 m buffer to train);
  labels with a `score` (pseudo-labels) below min_label_score are dropped; each label's file_name is swapped for the
  composite of the chosen input: rgb = the RGB composite (<images>/rgb/<frame>.png, BGR uint8, 528 / 570 / 645 nm),
  ms5 = the 5-band composite (<images>/ms5/<frame>.tif, read as float32 in band order 528-900 nm);
- one stage, nothing frozen (backbone_freeze 0); SGD, momentum 0.9, LR 3.389e-4, weight decay 1e-3, 120 warm-up
  iterations, 2 images per batch, at most 8000 iterations with the LR x 0.1 at 70% and 90%; ROI heads 512 regions
  per image (25% positive), RPN 1024 anchors;
- augmentation: rotation 0-360 deg, horizontal and vertical flips, short side 544-736 px (max 1100), random 512 px
  crop, brightness x 0.7-1.5, contrast x 0.6-1.3 (no hue / saturation jitter: channels are wavelengths); validation
  and test at a 640 px short side (~4.7 cm/px);
- validation mask AP50 every eval_period iterations (default max_iter / 20 = 400), early stopping after `patience`
  (8) evaluations without improvement; the best evaluation's checkpoint is the model;
- input ms5: the same recipe with a 5-band first layer: the RGB weights for 528 / 570 / 645 nm, the 680 / 900 nm
  weights start at zero (so training starts from the RGB model; detectree2 would leave them random), and bands 4-5
  are normalised with ImageNet's B / G means and std 1 (detectree2's 5-band setup).
After training, the best model runs on the validation frames and the operating threshold is the best validation F1
after overlap removal (as `trail evaluate` chooses it).

Writes:
  <out> (default results/training/<name>/): coco_train.json, coco_val.json (labels as trained), config.yaml,
      log.txt (detectron2 log), metrics.json, eval/ (COCO evaluator files), summary.json (validation AP50 per
      evaluation, best checkpoint, timings); the intermediate checkpoints only if keep_checkpoints
  <model_out> (default <out>/model/): model.pth (best checkpoint, weights only), config.yaml (detectron2 config to
      rebuild the model), model.json (name, input, threshold, training summary, composite constants copied from
      `composite_from`) -> usable by evaluate / predict / replay as a model folder.
"""
import json
import re
import time
from pathlib import Path

import numpy as np

from .common import COMPOSITE_KEYS, INPUT_EXT, check_input, frame_name, free_gpu, labels_subset, load_json, \
    resolve_model

SECTION_DEFAULTS = dict(
    name="trail_rgb_retrained",
    input="rgb",
    start="models/pretrained/250312_flexi.pth",
    labels="data/labels/trainval.json",
    split="data/labels/split.json",
    min_label_score=0.5,
    max_iter=8000,
    eval_period=None,
    patience=8,
    base_lr=3.389e-4,
    ims_per_batch=2,
    workers=4,
    seed=-1,
    out=None,
    model_out=None,
    keep_checkpoints=False,
    choose_threshold=True,
    composite_from="trail_rgb",
)
SIZE, MAX_SIZE, CROP = 640, 1100, 512
CONV1 = "backbone.bottom_up.stem.conv1.weight"


def make_trainer_class(size=SIZE, max_size=MAX_SIZE, crop=CROP):
    """detectree2's MyTrainer (early stopping on validation AP50, best checkpoint) with the recipe's augmentation,
    validation at the training scale and the COCO evaluator's files inside the run folder (not ./eval)."""
    import os

    import detectron2.data.transforms as T
    from detectron2.data import build_detection_test_loader, build_detection_train_loader
    from detectron2.evaluation import COCOEvaluator
    from detectree2.models.train import FlexibleDatasetMapper, MyTrainer

    class Trainer(MyTrainer):
        @classmethod
        def build_train_loader(cls, cfg):
            augs = [T.RandomRotation(angle=[0, 360], expand=False),
                    T.RandomFlip(prob=0.5, horizontal=True, vertical=False),
                    T.RandomFlip(prob=0.5, horizontal=False, vertical=True),
                    T.ResizeShortestEdge((int(size * 0.85), int(size * 1.15)), max_size=max_size, sample_style="range"),
                    T.RandomCrop("absolute", (crop, crop)),
                    T.RandomBrightness(0.7, 1.5), T.RandomContrast(0.6, 1.3)]  # both work on any number of bands
            return build_detection_train_loader(cfg, mapper=FlexibleDatasetMapper(cfg, is_train=True,
                                                                                  augmentations=augs))

        @classmethod
        def build_test_loader(cls, cfg, dataset_name):  # detectree2 validates at full size; match the training scale
            return build_detection_test_loader(cfg, dataset_name, mapper=FlexibleDatasetMapper(
                cfg, is_train=False, augmentations=[T.ResizeShortestEdge(size, max_size)]))

        @classmethod
        def build_evaluator(cls, cfg, dataset_name, output_folder=None):
            folder = output_folder or os.path.join(cfg.OUTPUT_DIR, "eval")
            os.makedirs(folder, exist_ok=True)
            return COCOEvaluator(dataset_name, cfg, True, folder)

    return Trainer


def write_coco(labels, split, part, kind, images, min_score, path):
    sub = labels_subset(labels, split[part], min_score)
    sub["images"] = [dict(im, file_name=str(Path(images) / kind / (frame_name(im["file_name"]) + INPUT_EXT[kind])))
                     for im in sub["images"]]
    missing = [im["file_name"] for im in sub["images"] if not Path(im["file_name"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} {part} images missing, e.g. {missing[0]}")
    path.write_text(json.dumps(sub))
    return len(sub["images"]), len(sub["annotations"])


def run(cfg):
    import torch
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances
    from detectron2.utils.logger import setup_logger
    from detectree2.models.train import setup_cfg

    sec = cfg.section("train", SECTION_DEFAULTS)
    kind = check_input(sec["input"])
    five = kind == "ms5"
    name, max_iter = sec["name"], int(sec["max_iter"])
    start = cfg.path(sec["start"])
    if start.is_dir():
        start = resolve_model(cfg, start).weights
    out = cfg.path(sec["out"]) if sec["out"] else cfg.results("training", name)
    model_out = cfg.path(sec["model_out"]) if sec["model_out"] else out / "model"
    if (model_out / "model.pth").exists():
        raise SystemExit(f"{model_out / 'model.pth'} exists; choose another train.name / model_out")
    out.mkdir(parents=True, exist_ok=True)
    setup_logger(output=str(out / "log.txt"))

    labels, split = load_json(cfg.path(sec["labels"])), load_json(cfg.path(sec["split"]))
    ds = {}
    for part in ("train", "val"):
        dn = f"trail_{name}_{part}"
        if dn in DatasetCatalog.list():
            DatasetCatalog.remove(dn)
            MetadataCatalog.remove(dn)
        n_img, n_ann = write_coco(labels, split, part, kind, cfg.dir("images"), sec["min_label_score"],
                                  out / f"coco_{part}.json")
        register_coco_instances(dn, {}, str(out / f"coco_{part}.json"), "")
        ds[part] = dict(name=dn, frames=n_img, crowns=n_ann)
        print(f"{part}: {n_img} frames, {n_ann} crowns ({kind})", flush=True)

    eval_period = int(sec["eval_period"] or max(max_iter // 20, 50))
    c = setup_cfg(update_model=str(start), trains=(ds["train"]["name"],), tests=(ds["val"]["name"],),
                  workers=int(sec["workers"]), ims_per_batch=int(sec["ims_per_batch"]), base_lr=float(sec["base_lr"]),
                  max_iter=max_iter, out_dir=str(out), resize="random", imgmode="ms" if five else "rgb",
                  num_bands=5 if five else 3, backbone_freeze=0, eval_period=eval_period)
    c.SOLVER.STEPS = (int(0.7 * max_iter), int(0.9 * max_iter))
    c.INPUT.FORMAT = "BGR"  # channels stay in stored order: no RGB flip of the bands
    c.INPUT.MIN_SIZE_TEST, c.INPUT.MAX_SIZE_TEST = SIZE, MAX_SIZE
    c.TEST.DETECTIONS_PER_IMAGE = 300
    c.MODEL.DEVICE = cfg["device"]
    c.SEED = int(sec["seed"])
    if c.SEED >= 0:  # default -1: unseeded, as the original runs
        from detectron2.utils.env import seed_all_rng
        seed_all_rng(c.SEED)
    (out / "config.yaml").write_text(c.dump())

    Trainer = make_trainer_class()
    trainer = Trainer(c, patience=int(sec["patience"]))
    trainer.resume_or_load(resume=False)
    if five and torch.load(str(start), map_location="cpu", weights_only=False)["model"][CONV1].shape[1] == 3:
        with torch.no_grad():  # detectree2 leaves the new 680 / 900 nm first-layer inputs random; start them at zero
            trainer.model.backbone.bottom_up.stem.conv1.weight[:, 3:] = 0
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0

    aps = [float(a) for a in trainer.APs]
    if not aps:
        raise SystemExit("no validation evaluation was recorded; nothing to save")
    best = int(np.argmax(aps)) + 1
    log = (out / "log.txt").read_text()
    it_times = [float(x) for x in re.findall(r"\stime: ([\d.]+)\s+last_time", log)]
    mem = [int(x) for x in re.findall(r"max_mem: (\d+)M", log)]
    summary = dict(name=name, input=kind, start=str(start), max_iter=max_iter, eval_period=eval_period,
                   # trainer.iter is reset when the best checkpoint is reloaded; training stops right after an evaluation
                   iterations_run=min(len(aps) * eval_period, max_iter),
                   early_stopped=bool(getattr(trainer, "early_stop", False)),
                   val_AP50=aps, best_evaluation=best, best_iteration=best * eval_period, best_val_AP50=max(aps),
                   wall_s=round(wall), s_per_iter=round(float(np.median(it_times)), 3) if it_times else None,
                   max_mem_MB=max(mem) if mem else None, train=ds["train"], val=ds["val"])
    del trainer
    free_gpu()

    # model folder: best checkpoint (weights only), config, model.json
    model_out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(str(out / f"model_{best}.pth"), map_location="cpu", weights_only=False)
    torch.save({"model": ck["model"]}, str(model_out / "model.pth"))
    c.defrost()
    c.MODEL.WEIGHTS = str(model_out / "model.pth")
    (model_out / "config.yaml").write_text(c.dump())
    info = dict(name=name, input=kind, threshold=None,
                bands_bgr_nm=[528, 570, 645] if not five else None, bands_nm=[528, 570, 645, 680, 900] if five else None,
                note=f"Mask R-CNN R-101 FPN fine-tuned from {start.name} on the "
                     f"{'5-band' if five else 'RGB'} composite (`trail train`)",
                training=dict(best_iteration=summary["best_iteration"], best_val_AP50=summary["best_val_AP50"],
                              iterations_run=summary["iterations_run"], run=str(out)))
    info = {k: v for k, v in info.items() if v is not None or k == "threshold"}
    if sec["composite_from"]:
        try:
            src = resolve_model(cfg, sec["composite_from"]).info
            info.update({k: src[k] for k in COMPOSITE_KEYS if k in src})
        except SystemExit:
            print(f"composite_from {sec['composite_from']!r}: no model.json; composite constants not copied")
    (model_out / "model.json").write_text(json.dumps(info, indent=1))

    if sec["choose_threshold"]:
        from .common import build_predictor, coco
        from .evaluate import (SECTION_DEFAULTS as EV, choose_threshold, clean_frames, from_results, infer,
                               sweep_thresholds, to_results)
        model = resolve_model(cfg, model_out)
        val_gt = coco(labels_subset(labels, split["val"]))
        names = [frame_name(val_gt.imgs[i]["file_name"]) for i in sorted(val_gt.getImgIds())]
        predictor = build_predictor(model, cfg["device"])
        preds = infer(predictor, cfg.dir("images"), kind, names)
        del predictor
        free_gpu()
        best_t, rows = choose_threshold(clean_frames(val_gt, from_results(to_results(preds, clean=True))),
                                        sweep_thresholds(EV["sweep"]))
        info["threshold"] = best_t["threshold"]
        info["threshold_source"] = "best validation F1 after overlap removal"
        summary["threshold"] = best_t
        (model_out / "model.json").write_text(json.dumps(info, indent=1))

    if not sec["keep_checkpoints"]:
        for p in list(out.glob("model_*.pth")) + [out / "last_checkpoint"]:
            if p.exists():
                p.unlink()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps({k: summary[k] for k in ("best_iteration", "best_val_AP50", "iterations_run",
                                                         "wall_s")}),
          f"threshold {info['threshold']} -> {model_out}", flush=True)
