"""Overlap removal for crown masks (clean_masks from scripts/crown_postprocess.py, unchanged).

Mask NMS (IoU > 0.3 or > 60% inside a better crown -> dropped), contested pixels to the higher score, crowns left with
< 50% of their area or < 1600 px dropped. Everything inside bounding boxes, so it is fast onboard.
"""
import numpy as np

IOU_MAX, CONTAIN_MAX, KEEP_FRAC, MIN_AREA = 0.3, 0.6, 0.5, 1600  # 1600 px ~ 1.3 m wide at 3.3 cm/px


def clean_masks(masks, scores):
    """Boolean masks (N, H, W) + scores -> (indices kept, best first; their non-overlapping crowns as
    (y0, y1, x0, x1, mask inside that box)). Everything is computed inside bounding boxes, so it is fast onboard."""
    boxes = []
    for r, c in zip(masks.any(2), masks.any(1)):
        ys, xs = np.flatnonzero(r), np.flatnonzero(c)
        boxes.append((ys[0], ys[-1] + 1, xs[0], xs[-1] + 1) if len(ys) else (0, 0, 0, 0))
    area = np.array([masks[i, y0:y1, x0:x1].sum() for i, (y0, y1, x0, x1) in enumerate(boxes)], float)

    def inter(i, k):
        y0, y1 = max(boxes[i][0], boxes[k][0]), min(boxes[i][1], boxes[k][1])
        x0, x1 = max(boxes[i][2], boxes[k][2]), min(boxes[i][3], boxes[k][3])
        return float((masks[i, y0:y1, x0:x1] & masks[k, y0:y1, x0:x1]).sum()) if y0 < y1 and x0 < x1 else 0.0

    kept = []
    for i in np.argsort(-np.asarray(scores), kind="mergesort"):
        if area[i] > 0 and all((n := inter(i, k)) / (area[i] + area[k] - n) <= IOU_MAX and n / area[i] <= CONTAIN_MAX
                               for k in kept):
            kept.append(i)
    owner = np.full(masks.shape[1:], -1, np.int32)
    for i in reversed(kept):  # paint lowest score first, so higher scores take contested pixels
        y0, y1, x0, x1 = boxes[i]
        owner[y0:y1, x0:x1][masks[i, y0:y1, x0:x1]] = i
    out_idx, out = [], []
    for i in kept:
        y0, y1, x0, x1 = boxes[i]
        crop = owner[y0:y1, x0:x1] == i
        if crop.sum() >= max(KEEP_FRAC * area[i], MIN_AREA):
            out_idx.append(int(i))
            out.append((y0, y1, x0, x1, crop))
    return out_idx, out
