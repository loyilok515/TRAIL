"""evaluate: score crown models on the labelled validation and test frames (config section `evaluate`).

For each model (a folder under models/, e.g. trail_rgb, trail_ms5, pretrained, or a trained model folder):
1. Inference on the validation frames (trainval labels restricted to split.json's `val` frames) and the test frames,
   on the model's input (RGB composite or 5-band composite): short side 640 px, detections >= 0.05 (at most 100),
   full-resolution masks. Then overlap removal (trail.core.postprocess.clean_masks: mask NMS + pixel ownership), as
   onboard.
2. Detection quality over every detection: COCO mask AP (IoU 0.50:0.95) and AP50 (pycocotools; checked against the
   module's own 101-point AP), precision / recall / F1 and crown-count error at score >= 0.5 (IoU 0.5, raw
   detections), and 95% bootstrap intervals over frames (2000 resamples).
3. Operating threshold: the best validation F1 after overlap removal (sweep 0.30-0.95; ties go to the higher
   threshold), unless the page fixes it. The test frames are only scored with it: precision / recall / F1 and matched
   / false / missed crowns after overlap removal, and the test errors split by frame edge and by whether they overlap
   a crown of the other set (IoU >= 0.25: an outline disagreement rather than a crown that is not there).
4. Optional paired bootstrap against another evaluated model (`paired_with`): the same resampled test frames (4000)
   score both models; AP50 and mask AP differences with 95% intervals and the share of resamples in which this model
   is ahead.
`test_labels` may list several test label sets; they are scored from the same predictions, and the first one draws
the overlays.
pipeline_scale (e.g. 0.6941 = 871 x 640): the model scored on the onboard pipeline's own input instead of the image
sets. The validation and test frames are rebuilt from the raw captures through the onboard preprocessing at that size
(radiance at full size, area downsample, the scaled alignment tables, fixed-point remap, sRGB lookup: as
mapping.frontend.FrontEnd.frame; irradiance = the flight median, as the image sets), overlap removal runs at that size
(its smallest crown scaled), and the masks are scored at the labels' size (bilinear upsampling). Results go to
<out>/<model>_<W>x<H>/.

Writes results/detection/evaluation/<model>/ (or <out>/<model>/):
  summary.json         model, input, threshold, validation and per-label-set test scores (with CIs)
  threshold.json       validation sweep, chosen threshold, test at the threshold and its error split
  per_frame.csv        per frame and label set: crowns, raw detections >= 0.5 / matched, crowns at the threshold /
                       matched / false / missed
  predictions_{val,test}.json        every detection (COCO results, image_id = frame name)
  predictions_{val,test}_clean.json  after overlap removal (apply the threshold to these)
  paired.json          paired bootstrap (if paired_with)
  overlays/<frame>.jpg test frames on the RGB composite: matched crowns green, false red, missed labels yellow
  report.md            a short table of the above
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

from ..core.postprocess import clean_masks
from .common import (IOU_THRS, MAX_DETS, SCORE_MIN, SIZE, ap101, at_edge, build_predictor, coco, cocoeval_segm,
                     crown_mask, display_image, encode, frame_name, free_gpu, labels_subset, load_json, match,
                     match_thresholds, predict, read_image, resolve_model, rle)

SECTION_DEFAULTS = dict(
    models=None,
    val_labels="data/labels/trainval.json",
    split="data/labels/split.json",
    test_labels=["data/labels/test.json"],
    threshold=None,
    sweep=[0.30, 0.95, 0.05],
    score_min=0.5,
    bootstrap=2000,
    paired_with=None,
    paired_bootstrap=4000,
    overlays=True,
    pipeline_scale=None,
    out=None,
)
NEAR_IOU = 0.25


# ---------------------------------------------------------------- inference

def infer(predictor, images, kind, names, full=None):
    """Per frame: every detection (scores best first, JSON RLEs), the overlap-removed crowns, forward-pass seconds.
    full: (W, H) of the labels when the frames are smaller (the pipeline's input): overlap removal at the frames' size
    with its smallest crown scaled, as onboard; masks upsampled to the labels' size for scoring."""
    import trail.core.postprocess as pp
    out = {}
    if names:
        predictor(read_image(images, kind, names[0]))  # warm-up
    for n in names:
        img = read_image(images, kind, n)
        scores, masks, dt = predict(predictor, img)
        h, w = img.shape[:2]
        small = full is not None and (w, h) != tuple(full)
        min_area = pp.MIN_AREA
        if small:
            pp.MIN_AREA = int(round(min_area * w * h / (full[0] * full[1])))
        try:
            idx, kept = clean_masks(masks, scores) if len(scores) else ([], [])
        finally:
            pp.MIN_AREA = min_area

        def up(m):
            return cv2.resize(m.astype(np.float32), tuple(full), interpolation=cv2.INTER_LINEAR) > 0.5 if small else m
        out[n] = dict(scores=scores, rles=[encode(up(m)) for m in masks],
                      clean_scores=scores[idx] if idx else np.zeros(0),
                      clean_rles=[encode(up(crown_mask(c, masks.shape[1:]))) for c in kept], seconds=dt)
    return out


def pipeline_frames(cfg, names, scale, out):
    """Frames rebuilt from the raw captures through the onboard preprocessing at scale (see the module docstring)
    -> out/rgb/<name>.png. Returns out (an image-set folder)."""
    import math
    from ..core.radiometry import WLS, Aligner, Radiometry, RGBComposite
    from ..core.tiff import parse_tiff
    from ..mapping.scaled import scaled_calib
    out = Path(out)
    (out / "rgb").mkdir(parents=True, exist_ok=True)
    radio = Radiometry()
    by_flight = {}
    for n in names:
        by_flight.setdefault(n.split("_IMG_")[0], []).append(n)
    for flight, ns in by_flight.items():
        p = cfg.flight_paths(flight)
        meta = json.loads((p["calib"] / "meta.json").read_text())
        roles = {int(k): int(v) for k, v in meta.get("band_roles", {}).items()}
        groups = {}
        for f in p["raw"].rglob("IMG_*_*.tif"):
            groups.setdefault(f.stem.rsplit("_", 1)[0], []).append(f)
        comp, align, raw_size = RGBComposite(meta), None, None
        E = {int(k): float(v) for k, v in meta["dls_median"].items()}
        for n in ns:
            imgs, metas = {}, {}
            for f in groups[n[len(flight) + 1:]]:
                img, m = parse_tiff(f.read_bytes())
                imgs[m.wl], metas[m.wl] = img, m
            if align is None:
                H0, W0 = imgs[roles.get(900, 900)].shape
                cam = scaled_calib(p["calib"], out / f"calib_{flight}", scale, (W0, H0))
                raw_size = tuple(cam["scale"]["raw_scaled"])
                align = Aligner(out / f"calib_{flight}" / "maps.npz")
            al = {}
            for wl in WLS:
                src = roles.get(wl, wl)
                r = radio.radiance(imgs[src], metas[src]) * np.float32(math.pi / E[wl])
                al[wl] = align(cv2.resize(r, raw_size, interpolation=cv2.INTER_AREA), wl)
            cv2.imwrite(str(out / "rgb" / f"{n}.png"), comp(al))
        print(f"{flight}: {len(ns)} frames rebuilt at scale {scale} -> {out / 'rgb'}", flush=True)
    return out


def to_results(preds, clean=False):
    s, r = ("clean_scores", "clean_rles") if clean else ("scores", "rles")
    return [{"image_id": n, "category_id": 1, "score": float(sc), "segmentation": seg}
            for n, p in preds.items() for sc, seg in zip(p[s], p[r])]


def from_results(results):
    """Saved COCO results (image_id = frame name) -> {frame: (scores best first, JSON RLEs)}."""
    by = {}
    for r in results:
        by.setdefault(r["image_id"], []).append(r)
    out = {}
    for n, rs in by.items():
        rs = sorted(rs, key=lambda r: -r["score"])
        out[n] = (np.array([r["score"] for r in rs]), [r["segmentation"] for r in rs])
    return out


# ---------------------------------------------------------------- scoring

def score_detections(gt, preds, score_min=0.5, n_boot=2000):
    """Every detection vs one label set: pycocotools mask AP / AP50, own AP (checked), P / R / F1 and count error at
    score >= score_min, bootstrap CIs. preds: {frame: (scores best first, JSON RLEs)}."""
    cat = gt.getCatIds()[0]
    frames, results = [], []
    for iid in sorted(gt.getImgIds()):
        name = frame_name(gt.imgs[iid]["file_name"])
        scores, segs = preds.get(name, (np.zeros(0), []))
        dt = [rle(s) for s in segs]
        g = [gt.annToRLE(a) for a in gt.loadAnns(gt.getAnnIds(imgIds=iid))]
        tp = match_thresholds(dt, g)
        keep = scores >= score_min
        frames.append(dict(name=name, scores=scores, tp=tp, n_gt=len(g), n_pred=int(keep.sum()),
                           tp50=int(tp[0][keep].sum())))
        results += [{"image_id": iid, "category_id": cat, "score": float(s), "segmentation": seg}
                    for s, seg in zip(scores, segs)]

    def scores_for(idx):
        s = np.concatenate([frames[i]["scores"] for i in idx])
        n_gt = sum(frames[i]["n_gt"] for i in idx)
        aps = [ap101(s, np.concatenate([frames[i]["tp"][t] for i in idx]), n_gt) for t in range(len(IOU_THRS))]
        tp = sum(frames[i]["tp50"] for i in idx)
        n_pred = sum(frames[i]["n_pred"] for i in idx)
        p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
        return dict(AP=float(np.mean(aps)), AP50=aps[0], precision=p, recall=r, F1=2 * p * r / max(p + r, 1e-9))

    ap, ap50 = cocoeval_segm(gt, results)
    full = scores_for(range(len(frames)))
    assert abs(full["AP50"] - ap50) < 0.005 and abs(full["AP"] - ap) < 0.005, (full, ap, ap50)
    rng = np.random.default_rng(0)
    boot = [scores_for(rng.integers(0, len(frames), len(frames))) for _ in range(n_boot)]
    ci = {k: [round(float(np.percentile([b[k] for b in boot], q)), 3) for q in (2.5, 97.5)] for k in full}
    err = np.array([f["n_pred"] - f["n_gt"] for f in frames])
    summary = dict(frames=len(frames), crowns=int(sum(f["n_gt"] for f in frames)), mask_AP=round(ap, 3),
                   mask_AP50=round(ap50, 3), **{k: round(float(full[k]), 3) for k in ("precision", "recall", "F1")},
                   score_min=score_min, ci95=ci, count_error_mean=round(float(err.mean()), 2),
                   count_error_abs_mean=round(float(np.abs(err).mean()), 2))
    return summary, frames


def clean_frames(gt, preds_clean):
    """Per labelled frame: overlap-removed crowns (best first) and the labelled crowns, as RLEs."""
    out = []
    for iid in sorted(gt.getImgIds()):
        im = gt.imgs[iid]
        scores, segs = preds_clean.get(frame_name(im["file_name"]), (np.zeros(0), []))
        out.append(dict(name=frame_name(im["file_name"]), scores=scores, dt=[rle(s) for s in segs],
                        gt=[gt.annToRLE(a) for a in gt.loadAnns(gt.getAnnIds(imgIds=iid))],
                        size=(im["height"], im["width"])))
    return out


def at_threshold(frames, t):
    """Precision / recall / F1 and matched / false / missed crowns of the overlap-removed crowns >= t (IoU 0.5)."""
    tp = n_pred = n_gt = 0
    for f in frames:
        keep = [d for d, s in zip(f["dt"], f["scores"]) if s >= t]
        hit, _, _ = match(keep, f["gt"])
        tp, n_pred, n_gt = tp + int(hit.sum()), n_pred + len(keep), n_gt + len(f["gt"])
    p, r = tp / max(n_pred, 1), tp / max(n_gt, 1)
    return dict(threshold=float(t), precision=p, recall=r, F1=2 * p * r / max(p + r, 1e-9), crowns=n_pred,
                labelled=n_gt, matched=tp, false=n_pred - tp, missed=n_gt - tp)


def error_split(frames, t):
    """Test errors at threshold t by frame edge and by overlap with a crown of the other set."""
    err = {f"{kind}: {where}, {near}": 0 for kind, nears in (("false", ("overlaps a labelled crown",
                                                                         "no labelled crown")),
                                                              ("missed", ("partly found", "not found")))
           for where in ("at edge", "interior") for near in nears}
    for f in frames:
        keep = [d for d, s in zip(f["dt"], f["scores"]) if s >= t]
        hit, free, ious = match(keep, f["gt"])
        for d in np.where(~hit)[0]:
            near = ious.shape[1] and ious[d].max() >= NEAR_IOU
            err[f"false: {'at edge' if at_edge(keep[d], f['size']) else 'interior'}, "
                f"{'overlaps a labelled crown' if near else 'no labelled crown'}"] += 1
        for g in np.where(free)[0]:
            near = ious.shape[0] and ious[:, g].max() >= NEAR_IOU
            err[f"missed: {'at edge' if at_edge(f['gt'][g], f['size']) else 'interior'}, "
                f"{'partly found' if near else 'not found'}"] += 1
    return err


def sweep_thresholds(spec):
    a, b, step = spec
    return [float(x) for x in np.round(np.arange(a, b + step / 2, step), 2)]


def choose_threshold(val_frames, sweep):
    """Best validation F1 (rounded to 3 decimals; ties go to the higher threshold)."""
    rows = [at_threshold(val_frames, t) for t in sweep]
    return max(rows, key=lambda s: (round(s["F1"], 3), s["threshold"])), rows


def paired(gt, preds_a, preds_b, n_boot=4000):
    """Paired bootstrap b - a over the test frames: AP50 and mask AP (top 100 per frame) on the same resamples."""
    def frames(preds):
        out = []
        for iid in sorted(gt.getImgIds()):
            scores, segs = preds.get(frame_name(gt.imgs[iid]["file_name"]), (np.zeros(0), []))
            scores, segs = scores[:MAX_DETS], segs[:MAX_DETS]
            g = [gt.annToRLE(a) for a in gt.loadAnns(gt.getAnnIds(imgIds=iid))]
            out.append((scores, match_thresholds([rle(s) for s in segs], g), len(g)))
        return out

    def aps(fr, idx):
        s = np.concatenate([fr[i][0] for i in idx])
        n_gt = sum(fr[i][2] for i in idx)
        v = [ap101(s, np.concatenate([fr[i][1][t] for i in idx]), n_gt) for t in range(len(IOU_THRS))]
        return v[0], float(np.mean(v))

    fa, fb = frames(preds_a), frames(preds_b)
    n = len(fa)
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, n, n) for _ in range(n_boot)]
    d = np.array([np.subtract(aps(fb, s), aps(fa, s)) for s in samples])
    full = np.subtract(aps(fb, range(n)), aps(fa, range(n)))
    return {k: dict(difference=round(float(full[j]), 3),
                    ci95=[round(float(np.percentile(d[:, j], q)), 3) for q in (2.5, 97.5)],
                    ahead_pct=round(100 * float((d[:, j] > 0).mean()), 1))
            for j, k in enumerate(("AP50", "mask_AP"))}


# ---------------------------------------------------------------- outputs

def draw_overlays(out_dir, images, gt_frames, t):
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in gt_frames:
        vis = display_image(images, f["name"])
        keep = [d for d, s in zip(f["dt"], f["scores"]) if s >= t]
        hit, free, _ = match(keep, f["gt"])

        def outline(r, colour, w):
            cs, _ = cv2.findContours(mask_util.decode(r), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.polylines(vis, cs, True, colour, w)

        for g in np.where(free)[0]:
            outline(f["gt"][g], (0, 255, 255), 2)
        for d, h in zip(keep, hit):
            outline(d, (0, 200, 0) if h else (0, 0, 255), 2)
        cv2.imwrite(str(out_dir / f"{f['name']}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])


def report(s, th, pair, path):
    def ci(x, k):
        return f"{x['mask_' + k] if k != 'F1' else x[k]:.3f} ({x['ci95'][k][0]:.3f}-{x['ci95'][k][1]:.3f})"

    lines = [f"# Evaluation: {s['model']}", "",
             f"Model folder `{s['model_dir']}`, input `{s['input']}` ({'RGB composite' if s['input'] == 'rgb' else '5-band composite'}), "
             f"short side {s['size']} px, detections >= {s['score_min_detections']} (max {s['max_detections']})."
             + (f" Frames rebuilt from the raw captures at the pipeline's size {s['frame'][0]} x {s['frame'][1]} "
                f"(scale {s['pipeline_scale']}); masks scored at the labels' size." if s.get("pipeline_scale") else ""),
             f"Operating threshold {s['threshold']:.2f} ({s['threshold_source']}); crowns after overlap removal.", "",
             "| Frames | Labels | Crowns | Mask AP50 (95% CI) | Mask AP (95% CI) | P / R / F1 at threshold | "
             "Matched / false / missed |", "|---|---|---|---|---|---|---|"]
    rows = [("validation", s["val"])] + [(k, v) for k, v in s["test"].items()]
    for lab, x in rows:
        a = x["at_threshold"]
        lines.append(f"| {'val' if lab == 'validation' else 'test'} ({x['frames']}) | {lab} | {x['crowns']} | "
                     f"{ci(x, 'AP50')} | {ci(x, 'AP')} | {a['precision']:.3f} / {a['recall']:.3f} / {a['F1']:.3f} | "
                     f"{a['matched']} / {a['false']} / {a['missed']} |")
    lines += ["", "Validation F1 by threshold (overlap-removed crowns): " +
              ", ".join(f"{r['threshold']:.2f}: {r['F1']:.3f}" for r in th["val_sweep"]), ""]
    first = next(iter(th["test_errors"]))
    lines += [f"Test errors at the threshold ({first}):", ""] + [f"- {k}: {v}" for k, v in th["test_errors"][first].items()]
    if pair:
        lines += ["", f"Paired bootstrap vs {pair['reference']} (this model - reference, {pair['resamples']} resamples "
                      f"of the test frames):", "", "| Labels | AP50 difference (95% CI) | Ahead | Mask AP difference "
                      "(95% CI) | Ahead |", "|---|---|---|---|---|"]
        for lab, d in pair["labels"].items():
            a, m = d["AP50"], d["mask_AP"]
            lines.append(f"| {lab} | {a['difference']:+.3f} ({a['ci95'][0]:+.3f} to {a['ci95'][1]:+.3f}) | "
                         f"{a['ahead_pct']}% | {m['difference']:+.3f} ({m['ci95'][0]:+.3f} to {m['ci95'][1]:+.3f}) | "
                         f"{m['ahead_pct']}% |")
    lines += ["", f"Forward pass: median {s['ms_per_frame']} ms per frame (GPU, frame in memory)."]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- command

def evaluate_model(cfg, sec, spec, out_root):
    model = resolve_model(cfg, spec)
    images = cfg.dir("images")
    labels = load_json(cfg.path(sec["val_labels"]))
    split = load_json(cfg.path(sec["split"])) if sec["split"] else None
    val_gt = coco(labels_subset(labels, split["val"]) if split else labels)
    tests = {Path(p).stem: coco(cfg.path(p)) for p in sec["test_labels"]}
    val_names = [frame_name(val_gt.imgs[i]["file_name"]) for i in sorted(val_gt.getImgIds())]
    test_names = []
    for g in tests.values():
        test_names += [n for n in (frame_name(g.imgs[i]["file_name"]) for i in sorted(g.getImgIds()))
                       if n not in test_names]
    name, full, frame = model.name, None, None
    if sec["pipeline_scale"]:
        from ..mapping.scaled import frame_size
        if model.input != "rgb":
            raise SystemExit(f"evaluate.pipeline_scale: the pipeline's input is the RGB composite, not {model.input}")
        im0 = next(iter(val_gt.imgs.values()))
        full = (int(im0["width"]), int(im0["height"]))
        frame = frame_size(*full, float(sec["pipeline_scale"]))
        name = f"{model.name}_{frame[0]}x{frame[1]}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    if full:
        images = pipeline_frames(cfg, val_names + test_names, float(sec["pipeline_scale"]), out / "input")
    print(f"{name}: {model.weights} ({model.input}); {len(val_names)} validation, {len(test_names)} test frames",
          flush=True)

    predictor = build_predictor(model, cfg["device"])
    pv = infer(predictor, images, model.input, val_names, full)
    pt = infer(predictor, images, model.input, test_names, full)
    del predictor
    free_gpu()
    for part, p in (("val", pv), ("test", pt)):
        (out / f"predictions_{part}.json").write_text(json.dumps(to_results(p)))
        (out / f"predictions_{part}_clean.json").write_text(json.dumps(to_results(p, clean=True)))
    raw = {k: from_results(to_results(p)) for k, p in (("val", pv), ("test", pt))}
    clean = {k: from_results(to_results(p, clean=True)) for k, p in (("val", pv), ("test", pt))}

    s_val, f_val = score_detections(val_gt, raw["val"], sec["score_min"], sec["bootstrap"])
    cval = clean_frames(val_gt, clean["val"])
    sweep = sweep_thresholds(sec["sweep"])
    best, rows = choose_threshold(cval, sweep)
    if sec["threshold"] is None:
        t, source = best["threshold"], "best validation F1"
    elif sec["threshold"] == "model":
        if model.threshold is None:
            raise SystemExit(f"evaluate.threshold 'model': {model.dir} has no threshold in model.json")
        t, source = model.threshold, "model.json"
    else:
        t, source = float(sec["threshold"]), "fixed on the page"
    s_val["at_threshold"] = at_threshold(cval, t)

    th = dict(val_sweep=rows, chosen_threshold=t, threshold_source=source, val_at_threshold=s_val["at_threshold"],
              test_at_threshold={}, test_errors={})
    s_test, f_test, c_test = {}, {}, {}
    for lab, g in tests.items():
        s_test[lab], f_test[lab] = score_detections(g, raw["test"], sec["score_min"], sec["bootstrap"])
        c_test[lab] = clean_frames(g, clean["test"])
        s_test[lab]["at_threshold"] = th["test_at_threshold"][lab] = at_threshold(c_test[lab], t)
        th["test_errors"][lab] = error_split(c_test[lab], t)

    pair = None
    ref = resolve_eval_dir(cfg, sec, sec["paired_with"]) if sec["paired_with"] else None
    if ref is not None and ref.resolve() != out.resolve():  # never pair a model with itself
        ref_preds = from_results(load_json(ref / "predictions_test.json"))
        pair = dict(reference=str(ref), resamples=sec["paired_bootstrap"],
                    labels={lab: paired(g, ref_preds, raw["test"], sec["paired_bootstrap"]) for lab, g in tests.items()})
        (out / "paired.json").write_text(json.dumps(pair, indent=1))

    times = [p["seconds"] for p in pt.values()]
    summary = dict(model=name, model_dir=str(model.dir), weights=str(model.weights),
                   config=str(model.config) if model.config else None, input=model.input, size=SIZE,
                   pipeline_scale=sec["pipeline_scale"], frame=list(frame) if frame else None,
                   score_min_detections=SCORE_MIN, max_detections=MAX_DETS, threshold=t, threshold_source=source,
                   val_labels=str(cfg.path(sec["val_labels"])), test_labels=[str(cfg.path(p)) for p in sec["test_labels"]],
                   val=s_val, test=s_test, ms_per_frame=round(1000 * float(np.median(times)), 1) if times else None)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "threshold.json").write_text(json.dumps(th, indent=1, default=float))

    with open(out / "per_frame.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "labels", "frame", "crowns", f"detections_{sec['score_min']}", "matched_raw",
                    "crowns_at_threshold", "matched", "false", "missed"])
        sets = [("val", "validation", f_val, cval)] + [("test", lab, f_test[lab], c_test[lab]) for lab in tests]
        for part, lab, fr, cf in sets:
            for f, c in zip(fr, cf):
                a = at_threshold([c], t)
                w.writerow([part, lab, f["name"], f["n_gt"], f["n_pred"], f["tp50"], a["crowns"], a["matched"],
                            a["false"], a["missed"]])
    if sec["overlays"]:
        draw_overlays(out / "overlays", cfg.dir("images"), c_test[next(iter(tests))], t)  # on the full-size composite
    report(summary, th, pair, out / "report.md")

    first = next(iter(tests))
    a = s_test[first]["at_threshold"]
    print(f"{name}: test ({first}) mask AP50 {s_test[first]['mask_AP50']:.3f}, mask AP {s_test[first]['mask_AP']:.3f}; "
          f"threshold {t:.2f} ({source}) -> P {a['precision']:.3f} R {a['recall']:.3f} F1 {a['F1']:.3f}"
          + "".join(f"; {lab}: F1 {s_test[lab]['at_threshold']['F1']:.3f}" for lab in list(tests)[1:])
          + f" -> {out}", flush=True)
    return summary


def resolve_eval_dir(cfg, sec, spec):
    """An evaluation folder: <evaluation out>/<spec>, <evaluation out>/<name of model spec>, or a path."""
    root = cfg.path(sec.get("out")) if sec.get("out") else cfg.dir("results") / "detection" / "evaluation"
    cands = [root / str(spec)]
    try:
        cands.append(root / resolve_model(cfg, spec).name)
    except SystemExit:
        pass
    cands.append(cfg.path(spec))
    for d in cands:
        if d is not None and (d / "predictions_test.json").exists():
            return d
    raise SystemExit(f"{spec!r}: no evaluation folder with predictions_test.json (looked in {root}); run evaluate first")


def run(cfg):
    sec = cfg.section("evaluate", SECTION_DEFAULTS)
    if isinstance(sec["test_labels"], str):
        sec["test_labels"] = [sec["test_labels"]]
    models = sec["models"] or [cfg["model"]]
    models = [models] if isinstance(models, str) else models
    out_root = cfg.path(sec["out"]) if sec["out"] else cfg.results("detection", "evaluation")
    out_root.mkdir(parents=True, exist_ok=True)
    if sec["paired_with"] in models:  # the reference first, so the others can be paired with it
        models = [sec["paired_with"]] + [m for m in models if m != sec["paired_with"]]
    elif sec["paired_with"]:
        resolve_eval_dir(cfg, sec, sec["paired_with"])  # fail before inference if the reference was never evaluated
    for spec in models:
        evaluate_model(cfg, sec, spec, out_root)
