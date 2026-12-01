"""label-package: pick frames for hand labelling and package them for CVAT (config section `label_package`).

Frame choice. Consecutive captures overlap ~80% (~6.5 m apart for a ~41 x 30 m footprint), so labelling every frame
wastes effort on the same trees. Each part's pool (split.json keys such as `test`, or `train` + `val`, or frame-name
globs such as "0013SET_*") is thinned greedily in name order: a frame is kept if its centre (GPS, UTM) is at least
min_dist_m from every frame already kept (default 20 m for test, 12 m for trainval: 15 and 27 frames for flights
0010-0012). Positions come from <images>/manifest.csv (`trail images`), else from the raw captures' GPS tags. The
choice does not depend on the input kind, so packages built with the same distances hold the same frames.

Display images. Labellers see a contrast-stretched version of the RGB composite's bands (R 645, G 570, B 528 nm),
rebuilt from the raw captures on the same pixel grid: radiance -> reflectance-like (the capture's own sunlight-sensor
irradiance) -> the flight's undistortion + alignment remap with Lanczos instead of bilinear interpolation; each band
of each frame stretched to its own percentiles: the low end (0.5%) over all pixels, the high end (99.5%) over
vegetation only (NDVI 900 / 680 nm > 0.3, if >= 2% of the frame), so bright bare ground clips to white instead of
squeezing the crowns. `display: composite` copies the network-input composite instead (no raw captures needed).
Labels drawn on either image line up with every composite; training and evaluation read the composites by frame name.

Pre-annotations. For the parts in preannotated_parts, the crowns of `preannotations` (a COCO file from
`trail preannotate`) with score >= min_score are copied as polygons for the chosen frames (labellers correct them).
The test frames are labelled from scratch (no pre-annotations), so that the evaluation does not inherit the
pretrained model's outlines.

Writes <out> (default results/label_package/): LABELLING.md (copied from the labels folder) and per part
<part>/images/<frame>.png, <part>/frames.txt and, for pre-annotated parts, <part>/preannotations.json (COCO 1.0,
file_name "<frame>.png"); package.json (frames and crowns per part).

CVAT steps (self-hosted in Docker, http://localhost:8080; one project with one polygon label `tree`):
1. Create one task per part (e.g. `test`, `trainval`) and upload <part>/images/*.png. In the task's Advanced
   configuration set Image quality to 100 (the default 70 re-compresses the images as JPEG).
2. Pre-annotated parts only: Actions -> Upload annotations -> format COCO 1.0 -> <part>/preannotations.json.
3. Label by the rules in LABELLING.md (every crown in the frame, outer crown outline, crowns cut by the frame edge
   included, skip crowns < ~1.5 m across).
4. Export: Actions -> Export task dataset -> COCO 1.0 (annotations only), or server-side:
       docker exec cvat_server bash -ic "python3 ~/manage.py shell -c \"from cvat.apps.dataset_manager.task import
       export_task; export_task(<task id>, '/tmp/<part>.zip', format_name='COCO 1.0')\""
       docker cp cvat_server:/tmp/<part>.zip .
   and save annotations/instances_default.json from the zip as data/labels/<part>.json (file names end in .png;
   `trail train` / `trail evaluate` match frames by name).
"""
import json
import shutil

import cv2
import numpy as np

from ..core.geometry import ll_to_utm, utm_zone
from ..training.common import (check_input, frame_name, frame_names, frame_positions, image_path, load_json,
                               raw_reflectance)

SECTION_DEFAULTS = dict(
    split="data/labels/split.json",
    parts={"test": ["test"], "trainval": ["train", "val"]},
    min_dist_m={"test": 20.0, "trainval": 12.0},
    preannotations=None,
    preannotated_parts=["trainval"],
    min_score=0.5,
    display="raw",
    input="rgb",
    out=None,
)
LO_PCT, HI_PCT, NDVI_VEG, MIN_VEG_FRAC = 0.5, 99.5, 0.3, 0.02
DISPLAY_BGR = (528, 570, 645)


def pool_names(entries, split, all_names):
    """Frame names of a part: split.json keys, frame names or globs over the available images."""
    import fnmatch
    out = []
    for e in entries:
        got = split[e] if split and e in split else fnmatch.filter(all_names, e)
        if not got:
            raise SystemExit(f"label_package: {e!r} is neither a split.json key nor matches any image")
        out += [n for n in got if n not in out]
    return out


def thin(names, xy, min_dist):
    """Greedy, in name order: keep a frame if it is >= min_dist from every kept frame."""
    chosen = []
    for n in sorted(names):
        if all(np.hypot(*(xy[n] - xy[c])) >= min_dist for c in chosen):
            chosen.append(n)
    return chosen


def stretch(a, veg):
    lo = np.percentile(a, LO_PCT)
    hi = np.percentile(a[veg] if veg.mean() > MIN_VEG_FRAC else a, HI_PCT)
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def display_from_raw(cfg, name):
    """Display image (BGR uint8) of one frame from its raw capture, or None without raw captures / calibration."""
    refl = raw_reflectance(cfg, name, DISPLAY_BGR + (680, 900), interp=cv2.INTER_LANCZOS4)
    if refl is None:
        return None
    veg = (refl[900] - refl[680]) / (refl[900] + refl[680] + 1e-9) > NDVI_VEG
    return np.dstack([stretch(refl[w], veg) for w in DISPLAY_BGR])


def run(cfg):
    sec = cfg.section("label_package", SECTION_DEFAULTS)
    kind = check_input(sec["input"])
    images = cfg.dir("images")
    out = cfg.path(sec["out"]) if sec["out"] else cfg.results("label_package")
    split = load_json(cfg.path(sec["split"])) if sec["split"] else None
    all_names = frame_names(images, kind)
    # a part set to null (or []) on the page is left out (nested sections merge key by key with the defaults)
    pools = {part: pool_names(entries, split, all_names) for part, entries in sec["parts"].items() if entries}
    names = sorted({n for p in pools.values() for n in p})
    ll = frame_positions(cfg, names)
    zone = utm_zone(float(np.median([lon for _, lon in ll.values()])))
    xy = {n: np.array(ll_to_utm(lat, lon, zone)[:2]) for n, (lat, lon) in ll.items()}
    pre = load_json(cfg.path(sec["preannotations"])) if sec["preannotations"] else None
    if sec["preannotated_parts"] and pre is None:
        print("label_package: no preannotations file given; packages without pre-annotations")
    pre_img = {frame_name(im["file_name"]): im for im in pre["images"]} if pre else {}
    labelling = cfg.dir("labels") / "LABELLING.md"
    out.mkdir(parents=True, exist_ok=True)
    if labelling.exists():
        shutil.copy(labelling, out / "LABELLING.md")

    summary = {}
    for part, pool in pools.items():
        dist = float(sec["min_dist_m"].get(part, 12.0)) if isinstance(sec["min_dist_m"], dict) else float(
            sec["min_dist_m"])
        chosen = thin(pool, xy, dist)
        d = out / part
        shutil.rmtree(d, ignore_errors=True)
        (d / "images").mkdir(parents=True)
        imgs, anns, sources = [], [], {"raw": 0, "composite": 0}
        for k, n in enumerate(chosen, 1):
            img = display_from_raw(cfg, n) if sec["display"] == "raw" else None
            if img is None:  # the RGB composite (also the first three bands of the 5-band composite)
                img = cv2.imread(str(image_path(images, "rgb", n)))
                sources["composite"] += 1
            else:
                sources["raw"] += 1
            cv2.imwrite(str(d / "images" / f"{n}.png"), img)
            imgs.append({"id": k, "file_name": f"{n}.png", "width": img.shape[1], "height": img.shape[0]})
            if pre and part in (sec["preannotated_parts"] or []) and n in pre_img:
                for a in pre["annotations"]:
                    if a["image_id"] == pre_img[n]["id"] and a.get("score", 1.0) >= sec["min_score"]:
                        anns.append({**{key: a[key] for key in ("segmentation", "area", "bbox", "iscrowd")},
                                     "id": len(anns) + 1, "image_id": k, "category_id": 1})
        if pre and part in (sec["preannotated_parts"] or []):
            coco = {"images": imgs, "annotations": anns,
                    "categories": [{"id": 1, "name": "tree", "supercategory": ""}]}
            (d / "preannotations.json").write_text(json.dumps(coco))
        (d / "frames.txt").write_text("\n".join(chosen) + "\n")
        summary[part] = dict(pool=len(pool), min_dist_m=dist, frames=len(chosen), preannotated_crowns=len(anns),
                             display_from=sources)
        print(f"{part}: {len(chosen)} of {len(pool)} frames (>= {dist} m apart), {len(anns)} pre-annotated crowns, "
              f"display images from {sources} -> {d}", flush=True)
    (out / "package.json").write_text(json.dumps(summary, indent=1))
