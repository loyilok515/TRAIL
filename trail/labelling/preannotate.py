"""preannotate: a model's crowns as COCO polygons, to pre-fill the labelling tool (config section `preannotate`).

Default model: detectree2's pretrained Mask R-CNN (models/pretrained, no training on these frames), on the RGB
composite at a 640 px short side (~4.7 cm/px, where the pretrained model does best on these frames). Every crown
with score >= score_min (0.3; at most `detections` per frame) becomes a polygon: the largest outer contour of its
mask, kept if its area is >= min_area_px, simplified by simplify_px (Douglas-Peucker, 1 px). Overlapping crowns are
kept unless `clean` (overlap removal as onboard). Labellers correct these instead of drawing every crown; the
package step (`trail label-package`) keeps those >= its min_score.

Frames: `frames` = null (every image of the input set), a list of frame names or globs (e.g. "0012SET_*"), or a
text file with one name per line.

Writes <out> (default results/preannotate/<model>_<input>.json): COCO 1.0 with images (file_name "<frame>.png",
width, height), annotations (polygon segmentation, area, bbox, iscrowd 0, score) and one category "tree".
"""
import json
import time

import cv2
import numpy as np

from ..core.postprocess import clean_masks
from ..training.common import (build_predictor, check_input, crown_mask, frame_names, free_gpu, predict, read_image,
                                resolve_model)

SECTION_DEFAULTS = dict(model="pretrained", input=None, frames=None, size=640, score_min=0.3, detections=300,
                        min_area_px=150, simplify_px=1.0, clean=False, out=None)


def to_polygon(mask, min_area_px, simplify_px):
    """Largest outer contour of a mask, simplified: (N, 2) int array or None."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_px:
        return None
    c = cv2.approxPolyDP(c, simplify_px, True).reshape(-1, 2)
    return c if len(c) >= 3 else None


def run(cfg):
    sec = cfg.section("preannotate", SECTION_DEFAULTS)
    model = resolve_model(cfg, sec["model"])
    kind = check_input(sec["input"] or model.input)
    frames = sec["frames"]
    if isinstance(frames, str) and not any(ch in frames for ch in "*?["):
        frames = cfg.path(frames)
    names = frame_names(cfg.dir("images"), kind, frames)
    out = cfg.path(sec["out"]) if sec["out"] else cfg.results("preannotate") / f"{model.name}_{kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    predictor = build_predictor(model, cfg["device"], size=int(sec["size"]), score_min=float(sec["score_min"]),
                                detections=int(sec["detections"]))
    res = dict(images=[], annotations=[], categories=[{"id": 1, "name": "tree", "supercategory": ""}])
    t0 = time.time()
    for k, n in enumerate(names, 1):
        img = read_image(cfg.dir("images"), kind, n)
        h, w = img.shape[:2]
        res["images"].append({"id": k, "file_name": f"{n}.png", "width": w, "height": h})
        scores, masks, _ = predict(predictor, img)
        if sec["clean"] and len(scores):
            idx, kept = clean_masks(masks, scores)
            scores, masks = scores[idx], [crown_mask(c, (h, w)) for c in kept]
        for m, s in zip(masks, scores):
            c = to_polygon(m, sec["min_area_px"], sec["simplify_px"])
            if c is None:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            res["annotations"].append({"id": len(res["annotations"]) + 1, "image_id": k, "category_id": 1,
                                       "segmentation": [c.flatten().astype(float).tolist()],
                                       "area": float(cv2.contourArea(c)), "bbox": [x, y, bw, bh], "iscrowd": 0,
                                       "score": float(s)})
    del predictor
    free_gpu()
    out.write_text(json.dumps(res))
    sc = np.array([a["score"] for a in res["annotations"]])
    print(f"{model.name} on {len(names)} {kind} frames, {1000 * (time.time() - t0) / max(len(names), 1):.0f} ms/frame: "
          f"{len(sc)} crowns >= {sec['score_min']}, {(sc >= 0.5).sum()} >= 0.5, {(sc >= 0.7).sum()} >= 0.7 -> {out}")
