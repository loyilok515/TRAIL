"""results-detection: every detector run side by side (config section `results`).

Reads the evaluation folders (`trail evaluate`, results/detection/evaluation/<run>/: summary.json, per_frame.csv,
predictions_test_clean.json) of the runs in results.detection_runs:
  pretrained          detectree2's pretrained Mask R-CNN (configs/evaluate_models.yaml)
  trail_rgb           the final detector, on the RGB composites of the image set
  trail_ms5           the 5-band comparison model
  trail_rgb_871x640   the final detector on the pipeline's own input (configs/evaluate_pipeline_input.yaml)
Writes results/detection/comparison/:
  summary.md, summary.json   test scores of every run (AP50 and mask AP with 95% CIs, P / R / F1 at its threshold,
                             matched / false / missed crowns, threshold, forward pass)
  frame_<name>.jpg           the test frame where the runs differ most: the hand labels, then each run's crowns at its
                             threshold (green matched, red false, yellow missed labels), on the RGB composite
  per_frame_f1.csv           per test frame, each run's F1 at its threshold
The frame where the runs differ most: the largest spread (max - min) of per-frame F1 over the runs; ties go to the
frame with the most labelled crowns found by some runs and missed by others.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

SECTION_DEFAULTS = dict(
    detection_runs=["pretrained", "trail_rgb", "trail_ms5", "trail_rgb_871x640"],
    labels="data/labels/test.json",
    evaluation=None,          # evaluation folders' parent; null = results/detection/evaluation
    mapping_flights=["0011SET", "0010SET"],   # results-mapping
    out=None,                 # null = results/
)
COLOURS = dict(matched=(0, 200, 0), false=(0, 0, 255), missed=(0, 255, 255), label=(255, 255, 255))


def _f1(m, f, x):
    return 2 * m / (2 * m + f + x) if (2 * m + f + x) else 1.0


def per_frame_f1(ev_dir):
    out = {}
    for r in csv.DictReader(open(Path(ev_dir) / "per_frame.csv")):
        if r["split"] == "test" and r["labels"] == "test":
            m, f, x = int(r["matched"]), int(r["false"]), int(r["missed"])
            out[r["frame"]] = (_f1(m, f, x), m, f, x)
    return out


def frame_crowns(ev_dir, frame, t, gt_rles):
    """A run's crowns on one frame at its threshold, matched against the labels: (crowns, hit per crown, missed per
    label)."""
    from ..training.common import match
    res = [r for r in json.loads((Path(ev_dir) / "predictions_test_clean.json").read_text())
           if r["image_id"] == frame and r["score"] >= t]
    res.sort(key=lambda r: -r["score"])
    dt = [dict(size=r["segmentation"]["size"], counts=r["segmentation"]["counts"].encode()) for r in res]
    hit, free, _ = match(dt, gt_rles)
    return dt, hit, free


def _outline(img, r, colour, w):
    cs, _ = cv2.findContours(mask_util.decode(r), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.polylines(img, cs, True, colour, w, cv2.LINE_AA)


def _title(img, lines):
    h = 34 * len(lines) + 12
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (12, 30 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def run(cfg):
    from ..training.common import coco, frame_name
    sec = cfg.section("results", SECTION_DEFAULTS)
    res_root = cfg.path(sec["out"]) if sec["out"] else cfg.dir("results")
    ev_root = cfg.path(sec["evaluation"]) if sec["evaluation"] else res_root / "detection" / "evaluation"
    out = res_root / "detection" / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in sec["detection_runs"] if (ev_root / r / "summary.json").exists()]
    missing = [r for r in sec["detection_runs"] if r not in runs]
    if missing:
        print(f"not evaluated yet (skipped): {missing}", flush=True)
    if not runs:
        raise SystemExit(f"no evaluation folders in {ev_root}: run `trail evaluate` first")
    S = {r: json.loads((ev_root / r / "summary.json").read_text()) for r in runs}
    F = {r: per_frame_f1(ev_root / r) for r in runs}
    # the summary table
    rows = []
    for r in runs:
        s = S[r]
        x = s["test"]["test"]
        a = x["at_threshold"]
        rows.append(dict(run=r, input=("pipeline " + "x".join(map(str, s["frame"]))) if s.get("pipeline_scale")
                         else s["input"], threshold=round(s["threshold"], 2), AP50=x["mask_AP50"],
                         AP50_ci=x["ci95"]["AP50"], AP=x["mask_AP"], AP_ci=x["ci95"]["AP"], precision=a["precision"],
                         recall=a["recall"], F1=a["F1"], matched=a["matched"], false=a["false"], missed=a["missed"],
                         ms_per_frame=s.get("ms_per_frame")))
    # the frame where the runs differ most
    frames = sorted(set.intersection(*(set(F[r]) for r in runs)))
    gt = coco(cfg.path(sec["labels"]))
    by_name = {frame_name(im["file_name"]): iid for iid, im in gt.imgs.items()}

    def disagreement(fr):
        f1 = [F[r][fr][0] for r in runs]
        return round(max(f1) - min(f1), 6)
    spread = {fr: disagreement(fr) for fr in frames}
    top = max(spread.values())
    cands = [fr for fr in frames if spread[fr] == top]
    found = {}
    for fr in cands:  # tie-break: labelled crowns found by some runs and missed by others
        iid = by_name[fr]
        g = [gt.annToRLE(a) for a in gt.loadAnns(gt.getAnnIds(imgIds=iid))]
        missed = np.array([frame_crowns(ev_root / r, fr, S[r]["threshold"], g)[2] for r in runs])
        found[fr] = int((missed.any(0) & ~missed.all(0)).sum())
    best = max(cands, key=lambda fr: (found[fr], fr))
    with open(out / "per_frame_f1.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame"] + [f"F1_{r}" for r in runs] + ["spread"])
        for fr in frames:
            w.writerow([fr] + [round(F[r][fr][0], 3) for r in runs] + [spread[fr]])
    # overlays of that frame: labels + one panel per run, on the full-size RGB composite
    iid = by_name[best]
    g = [gt.annToRLE(a) for a in gt.loadAnns(gt.getAnnIds(imgIds=iid))]
    base = cv2.imread(str(cfg.dir("images") / "rgb" / f"{best}.png"))
    panels = []
    lab = base.copy()
    for r in g:
        _outline(lab, r, COLOURS["label"], 3)
    panels.append(_title(lab, [f"{best}: hand labels ({len(g)} crowns)"]))
    for r in runs:
        dt, hit, free = frame_crowns(ev_root / r, best, S[r]["threshold"], g)
        img = base.copy()
        for k in np.where(free)[0]:
            _outline(img, g[k], COLOURS["missed"], 2)
        for d, h in zip(dt, hit):
            _outline(img, d, COLOURS["matched"] if h else COLOURS["false"], 3)
        f1, m, f, x = F[r][best]
        panels.append(_title(img, [f"{r} (threshold {S[r]['threshold']:.2f}): F1 {f1:.2f}",
                                   f"matched {m} (green), false {f} (red), missed {x} (yellow)"]))
    for old in out.glob("frame_*.jpg"):
        old.unlink()
    cols = 2 if len(panels) <= 4 else 3
    while len(panels) % cols:
        panels.append(np.full_like(panels[0], 255))
    grid = np.vstack([np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)])
    s = min(1.0, 2600 / grid.shape[1])
    grid = cv2.resize(grid, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / f"frame_{best}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = dict(runs=rows, frame=best, frame_f1={r: round(F[r][best][0], 3) for r in runs}, spread=spread[best],
               found_by_some_missed_by_others=found[best], evaluation=str(ev_root), labels=str(cfg.path(sec["labels"])))
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    L = ["# Detector runs on the test labels", "",
         f"Test labels `{sec['labels']}` ({len(frames)} frames); each run at its own operating threshold (best "
         "validation F1 after overlap removal); crowns after overlap removal. Evaluation folders: "
         f"`{ev_root}`.", "",
         "| Run | Input | Threshold | Mask AP50 (95% CI) | Mask AP (95% CI) | P / R / F1 | Matched / false / missed | "
         "Forward pass ms |", "|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['run']} | {x['input']} | {x['threshold']:.2f} | {x['AP50']:.3f} ({x['AP50_ci'][0]:.3f}-"
                 f"{x['AP50_ci'][1]:.3f}) | {x['AP']:.3f} ({x['AP_ci'][0]:.3f}-{x['AP_ci'][1]:.3f}) | "
                 f"{x['precision']:.3f} / {x['recall']:.3f} / {x['F1']:.3f} | {x['matched']} / {x['false']} / "
                 f"{x['missed']} | {x['ms_per_frame']} |")
    L += ["", f"## The frame where the runs differ most: {best}", "",
          f"Spread of per-frame F1 over the runs {spread[best]:.2f} (" +
          ", ".join(f"{r} {F[r][best][0]:.2f}" for r in runs) + f"); {found[best]} labelled crowns found by some runs "
          f"and missed by others. Overlays: `frame_{best}.jpg` (white: hand labels; green: matched, red: false, "
          "yellow: missed labels). Per-frame F1 of every run: `per_frame_f1.csv`."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"-> {out}")
    return res
