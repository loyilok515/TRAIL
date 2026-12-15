"""Slide / report figure: the final map of 0011SET on the Pix4D mosaic (panel (a) of map_on_mosaic.png alone, no zoom
box). The map is rotated so the field's long axis is horizontal (the angle of the smallest rectangle around the crowns)
and cropped to that rectangle; mosaic pixels without data are transparent, and a north arrow shows the rotation.
Runs the same comparison as results-mapping (trail/groundtruth/compare.py), writing its report to a scratch folder,
and swaps in this figure. Run from the TRAIL root:
    python docs/figures/map_accuracy/make_figure.py [scratch folder]
-> map_on_mosaic_overview.png and .pdf (transparent outside the mosaic) and .jpg (white there)"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from trail import config as trail_config
from trail.config import Config
from trail.groundtruth import compare

OUT = Path(__file__).parent / "map_on_mosaic_overview.png"
RUN = "results/mapping/0011SET"
PAD = 2.0  # m around the crowns, in the rotated frame


def long_axis_angle(P):
    """Angle (rad) of the long side of the minimum-area rectangle around points P (k, 2), in (-pi/2, pi/2]."""
    import cv2
    box = cv2.boxPoints(cv2.minAreaRect(P.astype(np.float32))).astype(float)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    a = math.atan2(e[1], e[0])
    if a > math.pi / 2:
        a -= math.pi
    elif a <= -math.pi / 2:
        a += math.pi
    return a


def overview(trees, conf_trees, matched_ids, sights, crowns, mos_in, mos, img, stats, ZOOM, flight, run_name, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.transforms import Affine2D
    from PIL import Image
    HALO = [pe.withStroke(linewidth=4.5, foreground="black", alpha=0.55)]
    T = mos.transform
    allp = np.vstack([tr["poly"] for tr in trees] + [sg["poly"] for sg in sights])
    # rotation about the crowns' centre that puts the field's long axis horizontal
    ang = long_axis_angle(allp)
    c = allp.mean(0)
    R = np.array([[math.cos(-ang), -math.sin(-ang)], [math.sin(-ang), math.cos(-ang)]])
    rot = lambda p: (np.asarray(p, float) - c) @ R.T + c  # noqa: E731
    q = rot(allp)
    olo, ohi = q.min(0) - PAD, q.max(0) + PAD
    # the mosaic pixels under the rotated window (its corners taken back to UTM), with no-data transparent
    corners = np.array([[olo[0], olo[1]], [ohi[0], olo[1]], [ohi[0], ohi[1]], [olo[0], ohi[1]]])
    back = (corners - c) @ R + c
    ulo, uhi = back.min(0), back.max(0)
    c0, c1 = max(int((ulo[0] - T.c) / T.a), 0), min(int(np.ceil((uhi[0] - T.c) / T.a)), img.shape[1])
    r0, r1 = max(int((uhi[1] - T.f) / T.e), 0), min(int(np.ceil((ulo[1] - T.f) / T.e)), img.shape[0])
    rgba = np.dstack([img[r0:r1, c0:c1], (mos.valid[r0:r1, c0:c1] * 255).astype(np.uint8)])
    f = T.a / 0.06
    if f < 1:
        import cv2
        rgba = cv2.resize(rgba, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    x0, y0 = T.c + c0 * T.a, T.f + r0 * T.e
    W = 16.0
    H = W * (ohi[1] - olo[1]) / (ohi[0] - olo[0])
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("none")
    ax.imshow(rgba, extent=[x0, x0 + (c1 - c0) * T.a, y0 + (r1 - r0) * T.e, y0], interpolation="bilinear",
              transform=Affine2D().rotate_around(c[0], c[1], -ang) + ax.transData)
    ax.set_xlim(olo[0], ohi[0])
    ax.set_ylim(olo[1], ohi[1])
    ax.set_aspect("equal")
    ax.axis("off")

    def outline(p, color, lw, ls="-", halo=True, z=3):
        p = rot(p)
        p = np.vstack([p, p[:1]])
        ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, ls=ls, zorder=z, path_effects=HALO if halo else None,
                solid_capstyle="round")

    for i in mos_in:
        outline(crowns.polys[i], "white", 1.6, ls=(0, (3, 2)), halo=False, z=2)
    for tr in conf_trees:
        outline(tr["poly"], compare.BLUE if tr["id"] in matched_ids else compare.ORANGE, 2.6)
    # scale bar (lengths are unchanged by the rotation) and north arrow, bottom right: on 0011's mosaic that corner is
    # the bare sand clearing, free of crowns, so dark ink with a light halo reads there
    INK = "#191919"
    LIGHT = [pe.withStroke(linewidth=4.0, foreground="white", alpha=0.6)]
    w, h = ohi[0] - olo[0], ohi[1] - olo[1]
    sx, sy = ohi[0] - 0.025 * w - 20, olo[1] + 0.05 * h
    ax.plot([sx, sx + 20], [sy, sy], color=INK, lw=5, solid_capstyle="butt", path_effects=LIGHT, zorder=6)
    ax.text(sx + 10, sy + 0.02 * h, "20 m", color=INK, ha="center", va="bottom", fontsize=22, path_effects=LIGHT,
            zorder=6)
    n = R @ np.array([0.0, 1.0])  # north in the rotated frame
    L = 0.10 * h
    nx, ny = sx + 10 - n[0] * L / 2, sy + 0.14 * h
    ax.annotate("", (nx + n[0] * L, ny + n[1] * L), (nx, ny), zorder=6,
                arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.45", color=INK, lw=3.5,
                                path_effects=LIGHT))
    ax.text(nx + n[0] * L * 1.3, ny + n[1] * L * 1.3, "N", color=INK, ha="center", va="center", fontsize=22,
            path_effects=LIGHT, zorder=6)
    fig.savefig(OUT, dpi=100, transparent=True)
    fig.savefig(OUT.with_suffix(".pdf"), dpi=150, transparent=True)  # outlines as vectors, mosaic at 150 dpi
    plt.close(fig)
    im = Image.open(OUT).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    Image.alpha_composite(bg, im).convert("RGB").save(OUT.with_suffix(".jpg"), quality=92)
    print(f"figure: {OUT} (+ .jpg, .pdf), size {im.size}, rotated {math.degrees(-ang):.1f} deg")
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
