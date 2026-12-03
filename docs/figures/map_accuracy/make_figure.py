"""Slide figure: the final map of 0011SET on the Pix4D mosaic (panel (a) of map_on_mosaic.png alone, sized for a slide,
no zoom box). Runs the same comparison as results-mapping (trail/groundtruth/compare.py), writing its report to a
scratch folder, and swaps in this figure. Run from the TRAIL root:
    python docs/figures/map_accuracy/make_figure.py [scratch folder]"""
import sys
import tempfile
from pathlib import Path

import numpy as np

from trail import config as trail_config
from trail.config import Config
from trail.groundtruth import compare

OUT = Path(__file__).parent / "map_on_mosaic_overview.png"
RUN = "results/mapping/0011SET"


def overview(trees, conf_trees, matched_ids, sights, crowns, mos_in, mos, img, stats, ZOOM, flight, run_name, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import cv2
    HALO = [pe.withStroke(linewidth=4.5, foreground="black", alpha=0.55)]
    T = mos.transform
    allp = np.vstack([tr["poly"] for tr in trees] + [sg["poly"] for sg in sights])
    lo, hi = allp.min(0), allp.max(0)
    pad = 3.0
    olo = np.maximum(lo - pad, [T.c, T.f + img.shape[0] * T.e])
    ohi = np.minimum(hi + pad, [T.c + img.shape[1] * T.a, T.f])
    W = 16.0
    H = W * (ohi[1] - olo[1]) / (ohi[0] - olo[0])
    fig = plt.figure(figsize=(W, H), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("#2b2b2a")
    c0, c1 = int((olo[0] - T.c) / T.a), int(np.ceil((ohi[0] - T.c) / T.a))
    r0, r1 = int((ohi[1] - T.f) / T.e), int(np.ceil((olo[1] - T.f) / T.e))
    c0, r0 = max(c0, 0), max(r0, 0)
    crop = img[r0:r1, c0:c1]
    f = T.a / 0.06
    if f < 1:
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    x0, y0 = T.c + c0 * T.a, T.f + r0 * T.e
    ax.imshow(crop, extent=[x0, x0 + (c1 - c0) * T.a, y0 + (r1 - r0) * T.e, y0], interpolation="bilinear")
    ax.set_xlim(olo[0], ohi[0])
    ax.set_ylim(olo[1], ohi[1])
    ax.set_aspect("equal")
    ax.axis("off")

    def outline(p, color, lw, ls="-", halo=True, z=3):
        q = np.vstack([p, p[:1]])
        ax.plot(q[:, 0], q[:, 1], color=color, lw=lw, ls=ls, zorder=z, path_effects=HALO if halo else None,
                solid_capstyle="round")

    for i in mos_in:
        outline(crowns.polys[i], "white", 1.6, ls=(0, (3, 2)), halo=False, z=2)
    for tr in conf_trees:
        outline(tr["poly"], compare.BLUE if tr["id"] in matched_ids else compare.ORANGE, 2.6)
    x, y = olo[0] + 0.04 * (ohi[0] - olo[0]), olo[1] + 0.06 * (ohi[1] - olo[1])
    ax.plot([x, x + 20], [y, y], color="white", lw=5, solid_capstyle="butt", path_effects=HALO, zorder=6)
    ax.text(x + 10, y + 0.025 * (ohi[1] - olo[1]), "20 m", color="white", ha="center", va="bottom", fontsize=22,
            path_effects=HALO, zorder=6)
    fig.savefig(OUT, dpi=100, facecolor="#2b2b2a")
    plt.close(fig)
    print("figure:", OUT, "size", fig.get_size_inches() * 100)
    return None


if __name__ == "__main__":
    scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="map_accuracy_"))
    cfg = trail_config.load("config.yaml")
    c = Config(dict(cfg, compare_mosaic=dict(cfg.get("compare_mosaic") or {}, run=str(cfg.path(RUN)),
                                             out=str(scratch))), cfg.root)
    c.page = cfg.page
    compare._figure = overview
    compare.run(c)
    print("report (scratch):", scratch / "report.md")
