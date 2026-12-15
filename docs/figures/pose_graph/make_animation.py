"""Animated versions of the mapping slide's pose graph, as MP4 videos on the slide's background (#FAFAF7). Same
880 x 480 canvas at 2x pixels as make_figures.py, so they line up with pose_graph_pass1.png and pose_graph_return.png:
  pose_graph_pass1.mp4  first pass only: C1-C4 arrive left to right, each with its GPS + attitude prior. Each capture's
                        crown sightings (grey dashed) and feature observations (orange) draw out from it; a tree or
                        feature track appears as an outline when first seen and turns solid once a second capture
                        sees it (triangulated).
  pose_graph_full.mp4   the same first pass, then the return pass C9-C11 flown right to left: its loop-closure
                        sightings (orange dashed) reach the same three trees, each tie marked by a ripple.
  pose_graph_pass2.mp4  the second half of pose_graph_full.mp4: the first pass is already complete and fixed, and
                        only the return pass and its loop closures animate.
Each plays once and ends holding the finished graph for 3 s (set looping in the player). H.264, BT.709. Needs ffmpeg.
Run from the TRAIL root: python docs/figures/pose_graph/make_animation.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from make_figures import (BODY, FEAT, FEAT_Y, FWD_SIGHT, INK, LIGHT, ORANGE, POSE_Y, PRIOR_Y, RET_SIGHT,  # noqa: E402
                          RET_Y, SCALE, TREE, TREE_LINE, TREE_Y, H, W, arrow, fp, fx, line, lw, rx, tx)
import matplotlib.pyplot as plt  # noqa: E402  (make_figures has already picked the Agg backend)
from matplotlib.patches import Circle, Rectangle  # noqa: E402

OUT = Path(__file__).parent
BG = "#FAFAF7"  # the slide's background
FPS = 30
MOVE, POP, EDGE, SOLID, GHOST, RIPPLE, GAP = 0.55, 0.35, 0.55, 0.35, 0.25, 0.7, 0.15  # seconds
LEAD_IN, BETWEEN_PASSES, HOLD = 0.5, 0.8, 3.0


def ramp(t, t0, d):
    return min(max((t - t0) / d, 0.0), 1.0)


def ease(p):  # ease-out cubic
    return 1 - (1 - p) ** 3


def pop(p):  # ease-out back: overshoots a little, then settles at 1
    c = 1.70158
    return 0.0 if p <= 0 else 1 + (c + 1) * (p - 1) ** 3 + c * (p - 1) ** 2


def schedule(with_return):
    """Start times of every step. A move is (start, duration, from x, to x) for the tip of a pass's arrow."""
    s = {"move": [], "pose": [], "edge": [], "rmove": [], "rpose": [], "redge": []}
    t = LEAD_IN
    for i in range(len(fx)):
        if i:
            s["move"].append((t, MOVE, fx[i - 1], fx[i]))
            t += MOVE
        s["pose"].append(t)
        t += POP
        s["edge"].append(t)
        t += EDGE + SOLID + GAP
    s["move"].append((t, MOVE * 0.6, fx[-1], 830))
    t += MOVE * 0.6
    if with_return:
        t += BETWEEN_PASSES
        for i in range(len(rx)):
            if i:
                s["rmove"].append((t, MOVE, rx[i - 1], rx[i]))
                t += MOVE
            s["rpose"].append(t)
            t += POP
            s["redge"].append(t)
            t += EDGE + RIPPLE * 0.5 + GAP
        s["rmove"].append((t, MOVE * 0.4, rx[-1], 110))
        t += MOVE * 0.4
    s["end"] = t + HOLD
    # when each tree / feature track is first and second seen: outline, then solid (triangulated)
    s["tree_seen"] = [sorted(s["edge"][i] + EDGE for i, j in FWD_SIGHT if j == n) for n in range(len(tx))]
    s["feat_seen"] = [sorted(s["edge"][i] + EDGE for i, k in FEAT if k == n) for n in range(len(fp))]
    return s


def tip(t, moves, start):
    x = start
    for t0, d, a, b in moves:
        if t >= t0:
            x = a + (b - a) * ease(ramp(t, t0, d))
    return x


def grow(ax, a, b, p, color, width, dash=None):
    line(ax, a, (a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p), color, width, dash=dash)


def text(ax, x, y, s, color, size):
    ax.text(x, y, s, ha="center", va="center", color=color, fontsize=size * 72 / 100, fontweight="medium", zorder=10)


def observed(ax, t, seen, x, y, r, ghost, solid, name=None):
    """A tree or feature track: an outline from its first sighting, solid from its second."""
    p = pop(ramp(t, seen[1], SOLID))
    g = pop(ramp(t, seen[0], GHOST))
    if g > 0 and p < 1:
        ax.add_patch(Circle((x, y), r * g, zorder=5, **ghost))
    if p > 0:
        ax.add_patch(Circle((x, y), r * p, zorder=5, **solid))
        if name:
            text(ax, x, y, name, INK, 28 * p)


def draw(ax, t, s, with_return):
    ax.cla()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)  # y down, as on the slide
    ax.set_aspect("equal")
    ax.axis("off")

    # first pass: sightings and observations draw out from each pose once it has arrived
    for i, j in FWD_SIGHT:
        p = ease(ramp(t, s["edge"][i], EDGE))
        if p > 0:
            grow(ax, (fx[i], POSE_Y), (tx[j], TREE_Y), p, BODY, 3, dash=(10, 8))
    for i, k in FEAT:
        p = ease(ramp(t, s["edge"][i], EDGE))
        if p > 0:
            grow(ax, (fx[i], POSE_Y), (fp[k], FEAT_Y), p, ORANGE, 2.5)
    x = tip(t, s["move"], fx[0])
    if x > fx[0] + 1:
        arrow(ax, (fx[0], POSE_Y), (x, POSE_Y))
    for i, px in enumerate(fx):  # GPS + attitude prior: link grows up from the pose, then the square pops
        p = ease(ramp(t, s["pose"][i] + 0.15, 0.3))
        if p > 0:
            grow(ax, (px, POSE_Y - 40), (px, PRIOR_Y + 14), p, INK, 3)
        q = pop(ramp(t, s["pose"][i] + 0.4, 0.3))
        if q > 0:
            ax.add_patch(Rectangle((px - 14 * q, PRIOR_Y - 14 * q), 28 * q, 28 * q, fc=LIGHT, ec=INK, lw=lw(3), zorder=4))
    for k, px in enumerate(fp):
        observed(ax, t, s["feat_seen"][k], px, FEAT_Y, 12,
                 dict(fc=BG, ec=ORANGE, lw=lw(2.5)), dict(fc=ORANGE, ec="none"))
    for j, px in enumerate(tx):
        observed(ax, t, s["tree_seen"][j], px, TREE_Y, 40,
                 dict(fc=BG, ec=TREE_LINE, lw=lw(3), linestyle=(0, (2.5, 2))),
                 dict(fc=TREE, ec=TREE_LINE, lw=lw(3)), name=f"T{j + 1}")
    for i, px in enumerate(fx):
        p = pop(ramp(t, s["pose"][i], POP))
        if p > 0:
            ax.add_patch(Circle((px, POSE_Y), 40 * p, fc=INK, ec="none", zorder=5))
            text(ax, px, POSE_Y, f"C{i + 1}", LIGHT, 28 * p)
    if not with_return:
        return

    # return pass: loop-closure sightings reach the same trees, each tie marked by a ripple
    for i, j in RET_SIGHT:
        p = ease(ramp(t, s["redge"][i], EDGE))
        if p > 0:
            grow(ax, (rx[i], RET_Y), (tx[j], TREE_Y), p, ORANGE, 4, dash=(10, 8))
        r = ramp(t, s["redge"][i] + EDGE, RIPPLE)
        if 0 < r < 1:
            ax.add_patch(Circle((tx[j], TREE_Y), 40 + 30 * ease(r), fill=False, ec=ORANGE, lw=lw(4),
                                alpha=1 - r, zorder=6))
    x = tip(t, s["rmove"], rx[0])
    if x < rx[0] - 1:
        arrow(ax, (rx[0], RET_Y), (x, RET_Y))
    for i, px in enumerate(rx):
        p = pop(ramp(t, s["rpose"][i], POP))
        if p > 0:
            ax.add_patch(Circle((px, RET_Y), 32 * p, fc=INK, ec="none", zorder=5))
            text(ax, px, RET_Y, f"C{i + 9}", LIGHT, 24 * p)


def render(name, with_return, from_return=False):
    """from_return: start LEAD_IN before the return pass, with the first pass already complete."""
    s = schedule(with_return)
    t0 = s["rpose"][0] - LEAD_IN if from_return else 0.0
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100 * SCALE, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    frames = int(round((s["end"] - t0) * FPS)) + 1
    with tempfile.TemporaryDirectory() as tmp:
        for f in range(frames):
            draw(ax, t0 + f / FPS, s, with_return)
            fig.canvas.draw()
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).save(f"{tmp}/{f:04d}.png")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(FPS), "-i", f"{tmp}/%04d.png",
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "18",
                        "-preset", "slow", "-tune", "animation", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
                        str(OUT / f"{name}.mp4")], check=True)
    plt.close(fig)
    print(f"{name}.mp4: {frames} frames, {frames / FPS:.1f} s")


if __name__ == "__main__":
    render("pose_graph_full", with_return=True)
    render("pose_graph_pass1", with_return=False)
    render("pose_graph_pass2", with_return=True, from_return=True)
    print("written to", OUT)
