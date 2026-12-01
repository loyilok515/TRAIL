"""predict: a model's crowns on every capture of a flight, no labels needed (config section `predict`).

Every image of the flight in the model's input set (<images>/rgb/<flight>_IMG_xxxx.png, or ms5/*.tif for a 5-band
model), with the evaluation's inference: short side 640 px, no test-time augmentation, detections >= 0.05 (at most
100), full-resolution masks; then overlap removal (trail.core.postprocess.clean_masks). The operating threshold
(model.json's, unless the page gives one) is applied to the overlap-removed crowns only for the reference file.

Writes results/predict/<model>/<flight>/ (or `out`):
  predictions.json        every detection (COCO results, image_id = frame name)
  predictions_clean.json  after overlap removal, every score
  summary.json            counts, threshold, ms per frame
and, with `reference: true`, the replay's reference crowns data/flights/<flight>/reference/crowns.json:
{frame name: [{score (4 decimals), size [H, W], counts (COCO RLE)}]} for the overlap-removed crowns >= the threshold
(frames without such a crown are left out). `trail replay` scores its online crowns against this file. The file is
replaced (written beside it, then renamed), never written through, so a hard link to an older copy keeps the old data.
"""
import json
import os

import numpy as np

from .common import INPUT_EXT, build_predictor, frame_names, free_gpu, resolve_model
from .evaluate import infer, to_results

SECTION_DEFAULTS = dict(flight=None, model=None, threshold=None, proposals=None, out=None, reference=False)


def reference_crowns(preds, threshold):
    """{frame: [{score, size, counts}]} of the overlap-removed crowns >= threshold, in frame order."""
    ref = {}
    for n, p in preds.items():
        for s, seg in zip(p["clean_scores"], p["clean_rles"]):
            if s >= threshold:
                ref.setdefault(n, []).append(dict(score=round(float(s), 4), size=seg["size"], counts=seg["counts"]))
    return ref


def run(cfg):
    sec = cfg.section("predict", SECTION_DEFAULTS)
    flight = sec["flight"] or cfg["flight"]
    model = resolve_model(cfg, sec["model"])
    th = float(sec["threshold"]) if sec["threshold"] is not None else model.threshold
    if th is None:
        raise SystemExit(f"predict: {model.dir} has no threshold in model.json; set predict.threshold")
    names = frame_names(cfg.dir("images"), model.input, [f"{flight}_*"])
    out = cfg.path(sec["out"]) if sec["out"] else cfg.results("predict", model.name, flight)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{model.name} ({model.input}) on {len(names)} {flight} frames, threshold {th}", flush=True)

    predictor = build_predictor(model, cfg["device"], proposals=sec["proposals"])
    preds = infer(predictor, cfg.dir("images"), model.input, names)
    del predictor
    free_gpu()
    raw, clean = to_results(preds), to_results(preds, clean=True)
    (out / "predictions.json").write_text(json.dumps(raw))
    (out / "predictions_clean.json").write_text(json.dumps(clean))
    ref = reference_crowns(preds, th)
    n_ref = sum(len(v) for v in ref.values())
    summary = dict(model=model.name, weights=str(model.weights), input=model.input, flight=flight,
                   images=str(cfg.dir("images") / model.input), extension=INPUT_EXT[model.input], frames=len(names),
                   proposals=sec["proposals"] or "config (1000)", detections=len(raw), clean_crowns=len(clean),
                   threshold=th, clean_crowns_at_threshold=n_ref,
                   ms_per_frame=round(1000 * float(np.median([p["seconds"] for p in preds.values()])), 1))
    if sec["reference"]:
        dst = cfg.flight_paths(flight)["reference"] / "crowns.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(json.dumps(ref))
        os.replace(tmp, dst)  # a new file: hard links to the previous one keep their content
        summary["reference"] = str(dst)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(raw)} detections, {len(clean)} after overlap removal, {n_ref} >= {th} -> {out}"
          + (f"; reference {summary['reference']}" if sec["reference"] else ""), flush=True)
