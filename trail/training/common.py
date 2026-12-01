"""Shared pieces of the labelling, training and evaluation commands.

- Models: a model is a folder holding its weights (model.pth, or the single .pth in it), optionally config.yaml (the
  detectron2 config `trail train` writes) and model.json (name, input kind, operating threshold). Without config.yaml
  the model is built from detectree2's defaults, which fit detectree2's pretrained RGB models (models/pretrained).
- Inference (evaluation, prediction): short side resized to 640 px (~4.7 cm/px, the training scale), no test-time
  augmentation, detections with score >= 0.05 (at most 100 per frame), masks pasted back at full frame size.
- Images: input kind `rgb` = the RGB composite (<images>/rgb/<frame>.png, BGR uint8, 528 / 570 / 645 nm), `ms5` = the
  5-band composite (<images>/ms5/<frame>.tif, uint8, 528 / 570 / 645 / 680 / 900 nm), passed to the network as
  float32 (8-bit 5-band arrays crash detectron2's resize).
- Labels: COCO files whose file_name is "<frame>.png"; frames are matched by name (file stem), so one label file
  serves every input kind. Saved predictions use the frame name as image_id.
- Scoring: greedy COCO matching (detections best first, each takes the best free labelled crown at IoU >= t) and
  COCO's 101-point interpolated AP, so bootstrap resamples can be scored without pycocotools.
- Raw reflectance: one capture's bands from the raw TIFFs -> reflectance-like values on the composites' pixel grid
  (the flight's remap tables), for display images and NDVI.
"""
import contextlib
import copy
import fnmatch
import io
import json
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

INPUT_EXT = {"rgb": ".png", "ms5": ".tif"}
SIZE, SCORE_MIN, MAX_DETS = 640, 0.05, 100
IOU_THRS = np.linspace(0.5, 0.95, 10)
COMPOSITE_KEYS = ("rgb", "ms5", "match_linear")  # composite constants a model was trained with (model.json)


def frame_name(file_name):
    return Path(str(file_name)).stem


def check_input(kind):
    if kind not in INPUT_EXT:
        raise SystemExit(f"input kind must be rgb (RGB composite) or ms5 (5-band composite), not {kind!r}")
    return kind


# ---------------------------------------------------------------- models

@dataclass
class Model:
    name: str
    dir: Path
    weights: Path
    config: Path | None
    input: str
    threshold: float | None
    info: dict = field(default_factory=dict)


def resolve_model(cfg, spec=None):
    """A model folder from a name under models/ (e.g. trail_rgb, pretrained) or a path (absolute or relative to the
    TRAIL folder, e.g. results/training/<run>/model). spec None = the page's `model`."""
    spec = spec or cfg["model"]
    d = cfg.dir("models") / str(spec)
    if not d.exists():
        d = cfg.path(spec)
    if d is None or not d.exists():
        raise SystemExit(f"model {spec!r}: no folder {cfg.dir('models') / str(spec)} or {cfg.path(spec)}")
    if d.is_file():
        raise SystemExit(f"model {spec!r}: give the model's folder, not a file")
    weights = d / "model.pth"
    if not weights.exists():
        pths = sorted(d.glob("*.pth"))
        if len(pths) != 1:
            raise SystemExit(f"model folder {d}: needs model.pth or exactly one .pth file (found {len(pths)})")
        weights = pths[0]
    info = json.loads((d / "model.json").read_text()) if (d / "model.json").exists() else {}
    config = d / "config.yaml" if (d / "config.yaml").exists() else None
    th = info.get("threshold")
    return Model(name=info.get("name", d.name), dir=d, weights=weights, config=config,
                 input=check_input(info.get("input", "rgb")), threshold=float(th) if th is not None else None,
                 info=info)


def model_cfg(model):
    """detectron2 config of a model: its config.yaml as dumped by training, else detectree2's defaults."""
    from detectron2.config import CfgNode
    if model.config:  # a full dump: build it directly (merging into get_cfg() trips over detectree2's keys / types)
        return CfgNode(CfgNode.load_yaml_with_base(str(model.config), allow_unsafe=True))
    from detectree2.models.train import setup_cfg
    tmp = tempfile.mkdtemp()  # setup_cfg creates its OUTPUT_DIR; nothing is written there
    try:
        five = model.input == "ms5"
        return setup_cfg(update_model=str(model.weights), out_dir=tmp, imgmode="ms" if five else "rgb",
                         num_bands=5 if five else 3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_predictor(model, device="cuda", size=SIZE, score_min=SCORE_MIN, detections=MAX_DETS, proposals=None):
    """detectron2 DefaultPredictor with the evaluation's settings (proposals None = the config's, 1000)."""
    from detectron2.engine import DefaultPredictor
    c = model_cfg(model)
    c.MODEL.WEIGHTS, c.MODEL.DEVICE = str(model.weights), device
    c.INPUT.MIN_SIZE_TEST, c.INPUT.MAX_SIZE_TEST = size, 4000
    c.MODEL.ROI_HEADS.SCORE_THRESH_TEST = score_min  # low, so AP sees the whole precision-recall curve
    c.TEST.DETECTIONS_PER_IMAGE = detections
    if proposals:
        c.MODEL.RPN.POST_NMS_TOPK_TEST = int(proposals)
    return DefaultPredictor(c)


def free_gpu():
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict(predictor, img):
    """(scores best first, boolean masks (N, H, W) in that order, seconds for the forward pass)."""
    t0 = time.time()
    inst = predictor(img)["instances"].to("cpu")
    dt = time.time() - t0
    s = inst.scores.numpy()
    order = np.argsort(-s, kind="mergesort")
    return s[order], inst.pred_masks.numpy()[order], dt


# ---------------------------------------------------------------- images

def image_path(images_dir, kind, name):
    return Path(images_dir) / kind / f"{name}{INPUT_EXT[kind]}"


def read_image(images_dir, kind, name):
    """A composite as the network takes it: rgb -> BGR uint8; ms5 -> float32 (H, W, 5), values 0-255."""
    path = image_path(images_dir, kind, name)
    if kind == "ms5":
        import rasterio
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # NotGeoreferencedWarning
            with rasterio.open(path) as r:
                return r.read().transpose(1, 2, 0).astype(np.float32)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return img


def display_image(images_dir, name):
    """The RGB composite as a BGR uint8 background for overlays and contact sheets."""
    return read_image(images_dir, "rgb", name)


def frame_names(images_dir, kind, patterns=None):
    """Frame names of the images of one kind; patterns: None (all), a list of names / globs, or a text file."""
    folder = Path(images_dir) / kind
    ext = INPUT_EXT[kind]
    allnames = sorted(p.stem for p in folder.glob(f"*{ext}"))
    if patterns is None:
        return allnames
    if isinstance(patterns, (str, Path)):
        patterns = Path(patterns).read_text().split()
    out = []
    for p in patterns:
        p = frame_name(p)
        got = fnmatch.filter(allnames, p) if any(c in p for c in "*?[") else [p] if p in allnames else []
        if not got:
            raise SystemExit(f"no {kind} image matches {p!r} in {folder}")
        out += [n for n in got if n not in out]
    return out


# ---------------------------------------------------------------- labels

def load_json(p):
    return json.loads(Path(p).read_text())


def coco(src):
    """pycocotools COCO from a file or a dict (quietly)."""
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        if isinstance(src, dict):
            c = COCO()
            c.dataset = copy.deepcopy(src)
            c.createIndex()
        else:
            c = COCO(str(src))
    return c


def labels_subset(labels, names, min_score=None):
    """COCO dict restricted to the frames in `names` (ids kept); annotations with a `score` below min_score dropped
    (pseudo-labels carry scores, hand labels do not)."""
    names = set(names)
    imgs = [im for im in labels["images"] if frame_name(im["file_name"]) in names]
    ids = {im["id"] for im in imgs}
    anns = [a for a in labels["annotations"] if a["image_id"] in ids
            and (min_score is None or a.get("score", 1.0) >= min_score)]
    return {"images": imgs, "annotations": anns, "categories": labels["categories"]}


# ---------------------------------------------------------------- masks, matching, AP

def encode(mask):
    """Boolean / uint8 mask -> COCO RLE with str counts (JSON-ready)."""
    r = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": r["size"], "counts": r["counts"].decode()}


def rle(seg):
    """A JSON RLE (str counts) -> pycocotools RLE (bytes counts)."""
    return {"size": seg["size"], "counts": seg["counts"].encode() if isinstance(seg["counts"], str) else seg["counts"]}


def crown_mask(crown, shape):
    """A clean_masks crown (y0, y1, x0, x1, mask in box) -> full-frame boolean mask."""
    y0, y1, x0, x1, crop = crown
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = crop
    return m


def match(dt, gt, thr=0.5):
    """Greedy matching, detections best first: (hit per detection, free per labelled crown, IoU matrix)."""
    ious = mask_util.iou(dt, gt, [0] * len(gt)) if dt and gt else np.zeros((len(dt), len(gt)))
    free, hit = np.ones(len(gt), bool), np.zeros(len(dt), bool)
    for d in range(len(dt)):
        c = np.where(free & (ious[d] >= thr))[0]
        if len(c):
            free[c[np.argmax(ious[d, c])]], hit[d] = False, True
    return hit, free, ious


def match_thresholds(dt, gt, thrs=IOU_THRS):
    """True positives (len(thrs), len(dt)) under COCO's greedy matching at each IoU threshold."""
    ious = mask_util.iou(dt, gt, [0] * len(gt)) if dt and gt else np.zeros((len(dt), len(gt)))
    tp = np.zeros((len(thrs), len(dt)), bool)
    for ti, t in enumerate(thrs):
        free = np.ones(len(gt), bool)
        for d in range(len(dt)):
            c = np.where(free & (ious[d] >= t))[0]
            if len(c):
                free[c[np.argmax(ious[d, c])]], tp[ti, d] = False, True
    return tp


def ap101(scores, tp, n_gt):
    """COCO 101-point interpolated AP of pooled detections (scores, true-positive flags) against n_gt crowns."""
    tp = tp[np.argsort(-scores, kind="mergesort")]
    tpc, fpc = np.cumsum(tp), np.cumsum(~tp)
    rc, pr = tpc / max(n_gt, 1), tpc / (tpc + fpc + np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    q = np.zeros(101)
    inds = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
    q[inds < len(pr)] = pr[inds[inds < len(pr)]]
    return float(q.mean())


def cocoeval_segm(gt, results):
    """pycocotools mask AP over results (list of dicts with int image ids): (AP, AP50). loadRes edits its input, so it
    gets a copy."""
    from pycocotools.cocoeval import COCOeval
    if not results:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(copy.deepcopy(results)), "segm")
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1])


def at_edge(r, size, edge_px=3):
    x, y, w, h = mask_util.toBbox(r)
    return bool(x <= edge_px or y <= edge_px or x + w >= size[1] - edge_px or y + h >= size[0] - edge_px)


# ---------------------------------------------------------------- raw captures -> reflectance

def capture_files(raw_dir, capture):
    """Band files of one capture (IMG_xxxx) under a flight's raw folder."""
    return sorted(Path(raw_dir).rglob(f"{capture}_*.tif"))


_ALIGN = {}


def raw_reflectance(cfg, name, wls, interp=cv2.INTER_LINEAR):
    """Reflectance-like bands {wl: float32 (H, W)} of one frame (<flight>_IMG_xxxx) on the composites' pixel grid:
    radiance from the TIFF constants, / (this capture's sunlight-sensor irradiance / pi), the flight's undistortion +
    alignment remap (maps.npz) with the given interpolation. Band roles from meta.json (another camera's band can fill
    a role). Returns None if the raw captures or the calibration are missing."""
    from ..core.radiometry import Radiometry
    from ..core.tiff import parse_tiff
    flight, capture = name.split("_", 1)
    p = cfg.flight_paths(flight)
    maps_path = p["calib"] / "maps.npz"
    files = capture_files(p["raw"], capture)
    if not files or not maps_path.exists():
        return None
    if flight not in _ALIGN:
        meta = json.loads((p["calib"] / "meta.json").read_text())
        roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
        with np.load(maps_path) as m:
            maps = {wl: (m[f"{wl}_x"], m[f"{wl}_y"]) for wl in sorted({int(k.split("_")[0]) for k in m.files})}
        _ALIGN.clear()  # one flight at a time (the tables are large)
        _ALIGN[flight] = dict(maps=maps, roles=roles, dls={int(k): float(v) for k, v in meta["dls_median"].items()},
                              radio=Radiometry())
    a = _ALIGN[flight]
    bands = {}
    for f in files:
        img, m = parse_tiff(f.read_bytes())
        bands[m.wl] = (img, m)
    out = {}
    for wl in wls:
        src = a["roles"].get(wl, wl)
        if src not in bands or wl not in a["maps"]:
            return None
        img, m = bands[src]
        E = m.irradiance if m.irradiance and m.irradiance > 0 else a["dls"][wl]
        refl = np.pi * a["radio"].radiance(img, m) / E
        out[wl] = cv2.remap(refl, *a["maps"][wl], interp, borderMode=cv2.BORDER_REFLECT)
    return out


def frame_positions(cfg, names):
    """(lat, lon) per frame: from <images>/manifest.csv (written by `trail images`) if it lists the frame, else from
    the raw capture's GPS tags."""
    import csv
    from ..core.tiff import parse_tiff
    pos = {}
    man = cfg.dir("images") / "manifest.csv"
    if man.exists():
        for r in csv.DictReader(open(man)):
            pos[r["name"]] = (float(r["lat"]), float(r["lon"]))
    out = {}
    for n in names:
        if n in pos:
            out[n] = pos[n]
            continue
        flight, capture = n.split("_", 1)
        files = capture_files(cfg.flight_paths(flight)["raw"], capture)
        if not files:
            raise SystemExit(f"no position for {n}: not in {man} and no raw capture {capture} of {flight}")
        _, m = parse_tiff(files[0].read_bytes(), image=False)
        out[n] = (m.lat, m.lon)
    return out
