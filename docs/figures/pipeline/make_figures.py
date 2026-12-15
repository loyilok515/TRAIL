"""Figures for the pipeline-overview slide: one 560 x 420 panel per stage, from flight 0011SET.
Run from the TRAIL root:  python docs/figures/pipeline/make_figures.py"""
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from pycocotools import mask as mask_util

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUN = Path("results/mapping/0011SET")
RAW = Path("data/flights/0011SET/raw/000")
OUT = Path(__file__).parent
W, H = 560, 420
INK, ACCENT, LIGHT = (59, 55, 35), (27, 129, 235), (247, 250, 250)  # BGR
FRAME, PREV = "0011SET_IMG_0060", "0011SET_IMG_0059"
NDVI_STOPS = np.array([[0.30, 40, 40, 215], [0.60, 80, 230, 250], [0.90, 50, 150, 30]])  # NDVI, B, G, R (as the map)


def ndvi_bgr(v):
    v = float(np.clip(v, NDVI_STOPS[0, 0], NDVI_STOPS[-1, 0]))
    return tuple(int(np.interp(v, NDVI_STOPS[:, 0], NDVI_STOPS[:, k])) for k in (1, 2, 3))


def cover(img, w=W, h=H):
    """Scale to cover w x h, centre-crop."""
    s = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y, x = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
    return r[y:y + h, x:x + w], s, x, y


def frame(name):
    return cv2.imread(str(RUN / "frames" / f"{name}.jpg"))


def masks(name):
    return [(m["score"], mask_util.decode(m)) for m in json.load(open(RUN / "masks.json"))[name]]


def text(img, s, org, scale=0.62, col=INK, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)


def capture():
    """Five raw band images (16-bit), fanned like a stack."""
    names = {1: "570 nm", 2: "528 nm", 3: "645 nm", 4: "680 nm", 5: "900 nm (NIR)"}
    canvas = np.full((H, W, 3), 255, np.uint8)
    tw, th = 340, 255
    for i, k in enumerate(range(1, 6)):
        b = cv2.imread(str(RAW / f"IMG_{FRAME.split('_')[-1]}_{k}.tif"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        lo, hi = np.percentile(b, (1, 99.5))
        g = (np.clip((b - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        g = cv2.cvtColor(cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
        x, y = 10 + i * 50, 10 + i * 36
        cv2.rectangle(canvas, (x - 3, y - 3), (x + tw + 2, y + th + 2), INK, -1)
        canvas[y:y + th, x:x + tw] = g
        lab = names[k]
        (lw, lh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(canvas, (x, y), (x + lw + 12, y + lh + 12), INK, -1)
        text(canvas, lab, (x + 6, y + lh + 6), 0.6, LIGHT)
    cv2.imwrite(str(OUT / "capture.png"), canvas)


def recognition():
    img = frame(FRAME)
    over = img.copy()
    edges = []
    for _, m in masks(FRAME):
        over[m > 0] = (255, 255, 255)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edges += cs
    img = cv2.addWeighted(img, 0.8, over, 0.2, 0)
    cv2.drawContours(img, edges, -1, ACCENT, 4, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "recognition.png"), cover(img)[0])


def features():
    """Consecutive captures stacked: the newer one's lower part above the older one's upper part, with matches."""
    with open(RUN / "matches.pkl", "rb") as fh:
        import pickle
        while True:
            a, b, m = pickle.load(fh)
            if (a, b) == (PREV, FRAME):
                break
    pa, pb = m["pa"].astype(np.float64), m["pb"].astype(np.float64)
    _, inl = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 1.5, 0.999)
    inl = inl.ravel().astype(bool)
    ia, ib = frame(PREV), frame(FRAME)
    dx, dy = np.median(pb[inl] - pa[inl], axis=0)  # the overlap: pb ~ pa + (dx, dy)
    gap = 16
    pw = (W - gap) // 2  # each crop shown pw x H
    ch = int(ia.shape[0] - abs(dy))  # crop rows: the overlap's full height
    cw = round(ch * pw / H)
    ya0 = int(max(0, -dy))
    xa0 = int((ia.shape[1] - abs(dx) - cw) / 2 + max(0, -dx))
    xb0, yb0 = int(xa0 + dx), int(ya0 + dy)
    s = H / ch
    crop = lambda im, x0, y0: cv2.resize(im[y0:y0 + ch, x0:x0 + cw], (pw, H), interpolation=cv2.INTER_AREA)
    canvas = np.full((H, W, 3), 255, np.uint8)
    canvas[:, :pw] = crop(ia, xa0, ya0)
    canvas[:, pw + gap:pw + gap + pw] = crop(ib, xb0, yb0)
    inside = lambda p, x0, y0: (p[:, 0] >= x0 + 4) & (p[:, 0] < x0 + cw - 4) & (p[:, 1] >= y0 + 4) & (p[:, 1] < y0 + ch - 4)
    keep = inl & inside(pa, xa0, ya0) & inside(pb, xb0, yb0)
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(keep), size=min(45, keep.sum()), replace=False)
    for i in idx:
        p1 = (int((pa[i, 0] - xa0) * s), int((pa[i, 1] - ya0) * s))
        p2 = (int((pb[i, 0] - xb0) * s) + pw + gap, int((pb[i, 1] - yb0) * s))
        cv2.line(canvas, p1, p2, ACCENT, 2, cv2.LINE_AA)
        for p in (p1, p2):
            cv2.circle(canvas, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 4, ACCENT, 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "features.png"), canvas)
    print("features: %d matches, %d inliers, %d drawn" % (len(pa), inl.sum(), len(idx)))


def mapping():
    """Tree outlines (NDVI fill) and the fitted capture track, rotated so the flight lines run across."""
    caps = list(csv.DictReader(open(RUN / "captures.csv")))
    lat0, lon0 = float(caps[0]["fitted_lat"]), float(caps[0]["fitted_lon"])
    kx, ky = 111320 * np.cos(np.radians(lat0)), 110540

    def xy(lon, lat):
        return np.c_[(np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * ky]

    P = xy([float(c["fitted_lon"]) for c in caps], [float(c["fitted_lat"]) for c in caps])
    on = np.array([c["gate_reason"] == "on transect" for c in caps])
    d = np.diff(P[on], axis=0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    th = 0.5 * np.angle(np.mean(np.exp(2j * ang)))  # flight-line direction, sign-free
    R = np.array([[np.cos(-th), -np.sin(-th)], [np.sin(-th), np.cos(-th)]])
    Pr = P @ R.T
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    for f in json.load(open(RUN / "tree_outlines.geojson"))["features"]:
        pr = f["properties"]
        ring = np.array(f["geometry"]["coordinates"][0])
        q = xy(ring[:, 0], ring[:, 1]) @ R.T
        b, g, r = ndvi_bgr(pr["ndvi"] if pr["ndvi"] is not None else 0.6)
        ax.fill(q[:, 0], q[:, 1], color=(r / 255, g / 255, b / 255), alpha=0.85 if pr["confident"] else 0.3,
                ec="#4F7A47", lw=0.6)
    ax.plot(Pr[:, 0], Pr[:, 1], color="#9AA5A7", lw=1.2, zorder=3)
    runs = np.split(np.flatnonzero(on), np.flatnonzero(np.diff(np.flatnonzero(on)) > 1) + 1)
    for k in runs:  # unbroken stretches on a transect
        if len(k) < 4:
            continue
        ax.plot(Pr[k, 0], Pr[k, 1], color="#23373B", lw=2.2, zorder=4)
        ax.scatter(Pr[k, 0], Pr[k, 1], s=9, color="#23373B", zorder=5)
        mid = Pr[k].mean(axis=0)
        step = np.sign(Pr[k[-1], 0] - Pr[k[0], 0]) * 6  # direction of travel along the line
        ax.annotate("", xy=(mid[0] + step, mid[1]), xytext=(mid[0] - step, mid[1]), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color="#EB811B", lw=2.5, mutation_scale=18))
    ax.set_aspect("equal")
    ax.axis("off")
    x0, x1 = np.percentile(Pr[on, 0], (0, 100))
    y0, y1 = np.percentile(Pr[on, 1], (0, 100))
    cx, cy, half_w = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2 + 12, ((y1 - y0) / 2 + 12) * W / H)
    ax.set_xlim(cx - half_w, cx + half_w)
    ax.set_ylim(cy - half_w * H / W, cy + half_w * H / W)
    fig.savefig(OUT / "mapping.png", dpi=100, facecolor="white")
    plt.close(fig)


def health():
    """The capture's crowns filled by their NDVI (the per-tree value the map keeps)."""
    img = frame(FRAME)
    rows = [r for r in csv.DictReader(open(RUN / "crowns.csv")) if r["image"] == FRAME]
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(img, 0.45, grey, 0.55, 0)
    over, edges, labels = out.copy(), [], []
    for _, m in masks(FRAME):
        ys, xs = np.nonzero(m)
        cr, cc = ys.mean(), xs.mean()
        r = min(rows, key=lambda r: (float(r["centroid_row"]) - cr) ** 2 + (float(r["centroid_col"]) - cc) ** 2)
        if (float(r["centroid_row"]) - cr) ** 2 + (float(r["centroid_col"]) - cc) ** 2 > 15 ** 2:
            continue
        v = float(r["ndvi"])
        over[m > 0] = ndvi_bgr(v)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        edges += cs
        labels.append((f"{v:.2f}", (int(cc), int(cr))))
    out = cv2.addWeighted(out, 0.25, over, 0.75, 0)
    cv2.drawContours(out, edges, -1, (255, 255, 255), 2, cv2.LINE_AA)
    out, s, ox, oy = cover(out)
    for lab, (x, y) in labels:
        x, y = int(x * s - ox), int(y * s - oy)
        if not (25 < x < W - 25 and 12 < y < H - 50):
            continue
        (lw, lh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x - lw // 2 - 4, y - lh // 2 - 5), (x + lw // 2 + 4, y + lh // 2 + 5), (255, 255, 255), -1)
        text(out, lab, (x - lw // 2, y + lh // 2), 0.55, INK)
    # colour bar
    x0, x1, y0 = 120, W - 50, H - 30
    cv2.rectangle(out, (0, y0 - 10), (W, H), (255, 255, 255), -1)
    for x in range(x0, x1):
        cv2.line(out, (x, y0), (x, y0 + 18), ndvi_bgr(0.3 + 0.6 * (x - x0) / (x1 - x0)), 1)
    text(out, "NDVI 0.3", (12, y0 + 15), 0.55)
    text(out, "0.9", (x1 + 8, y0 + 15), 0.55)
    cv2.imwrite(str(OUT / "health.png"), out)


def mapping_pdf(pad_m=1.5, width_in=5.6):
    """mapping() as a vector PDF for the report: the same map and track, cropped top and bottom to the confident trees
    and the passes (left and right as the slide panel), one arrow per row, and an NDVI colour bar below."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    caps = list(csv.DictReader(open(RUN / "captures.csv")))
    lat0, lon0 = float(caps[0]["fitted_lat"]), float(caps[0]["fitted_lon"])
    kx, ky = 111320 * np.cos(np.radians(lat0)), 110540

    def xy(lon, lat):
        return np.c_[(np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * ky]

    P = xy([float(c["fitted_lon"]) for c in caps], [float(c["fitted_lat"]) for c in caps])
    on = np.array([c["gate_reason"] == "on transect" for c in caps])
    line = np.array([int(c["line"]) for c in caps])
    d = np.diff(P[on], axis=0)
    th = 0.5 * np.angle(np.mean(np.exp(2j * np.arctan2(d[:, 1], d[:, 0]))))
    R = np.array([[np.cos(-th), -np.sin(-th)], [np.sin(-th), np.cos(-th)]])
    Pr = P @ R.T
    trees = []
    for f in json.load(open(RUN / "tree_outlines.geojson"))["features"]:
        ring = np.array(f["geometry"]["coordinates"][0])
        trees.append((xy(ring[:, 0], ring[:, 1]) @ R.T, f["properties"]))
    # left / right as the slide panel; top / bottom: the confident trees in that window and the passes
    x0, x1 = Pr[on, 0].min() - 12, Pr[on, 0].max() + 12
    ys = [Pr[on, 1]] + [q[(q[:, 0] > x0) & (q[:, 0] < x1), 1] for q, pr in trees if pr["confident"]]
    ys = np.concatenate(ys)
    y0, y1 = ys.min() - pad_m, ys.max() + pad_m
    map_h = width_in * (y1 - y0) / (x1 - x0)
    bar_h = 0.5
    fig = plt.figure(figsize=(width_in, map_h + bar_h))
    ax = fig.add_axes([0, bar_h / (map_h + bar_h), 1, map_h / (map_h + bar_h)])
    for q, pr in trees:
        b, g, r = ndvi_bgr(pr["ndvi"] if pr["ndvi"] is not None else 0.6)
        ax.fill(q[:, 0], q[:, 1], color=(r / 255, g / 255, b / 255), alpha=0.85 if pr["confident"] else 0.3,
                ec="#4F7A47", lw=0.6)
    ax.plot(Pr[:, 0], Pr[:, 1], color="#9AA5A7", lw=1.2, zorder=3)
    idx = np.flatnonzero(on)
    for k in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        if len(k) < 4:
            continue
        ax.plot(Pr[k, 0], Pr[k, 1], color="#23373B", lw=2.2, zorder=4)
        ax.scatter(Pr[k, 0], Pr[k, 1], s=9, color="#23373B", zorder=5)
    rows = []  # the block is flown twice: lines over the same row, in the same direction, share one arrow
    for L in np.unique(line[on]):
        k = np.flatnonzero(on & (line == L))
        if len(k) < 4:
            continue
        sgn = np.sign(Pr[k[-1], 0] - Pr[k[0], 0])
        row = next((r for r in rows if r[0] == sgn and abs(Pr[r[1], 1].mean() - Pr[k, 1].mean()) < 4), None)
        if row is None:
            rows.append([sgn, k])
        else:
            row[1] = np.r_[row[1], k]
    for sgn, k in rows:
        mid = Pr[k].mean(axis=0)
        ax.annotate("", xy=(mid[0] + 6 * sgn, mid[1]), xytext=(mid[0] - 6 * sgn, mid[1]), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color="#EB811B", lw=2.5, mutation_scale=18))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")
    # NDVI colour bar: the map's own scale (NDVI_STOPS)
    cmap = LinearSegmentedColormap.from_list(
        "ndvi", [(round(float((v - 0.3) / 0.6), 6), (r / 255, g / 255, b / 255)) for v, b, g, r in NDVI_STOPS])
    H_in = map_h + bar_h
    cax = fig.add_axes([0.36, 0.42 * bar_h / H_in, 0.4, 0.17 * bar_h / H_in])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0.3, 0.9), cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0.3, 0.45, 0.6, 0.75, 0.9])
    cb.ax.tick_params(labelsize=7, length=2, colors="#666666", labelcolor="#191919")
    cb.outline.set_visible(False)
    cax.text(-0.03, 0.5, "tree NDVI", transform=cax.transAxes, ha="right", va="center", fontsize=8, color="#191919")
    fig.savefig(OUT / "mapping.pdf", facecolor="white")
    plt.close(fig)
    print(f"mapping.pdf: {width_in} x {H_in:.2f} in (map {x1 - x0:.0f} x {y1 - y0:.0f} m)")


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or ["capture", "recognition", "features", "mapping", "health", "mapping_pdf"]
    for n in names:
        globals()[n]()
    print("written to", OUT)
