"""The mapping slide's pose graph as two stackable images for a PowerPoint animation (same 880 x 480 canvas, 2x pixels):
  pose_graph_pass1.png   first pass: poses C1-C4 with GPS + attitude priors, feature tracks, trees and crown sightings
  pose_graph_return.png  return pass only (transparent): poses C9-C11 flown right to left, loop-closure sightings
Also written as .svg. Run from the TRAIL root: python docs/figures/pose_graph/make_figures.py"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle  # noqa: E402

OUT = Path(__file__).parent
W, H, SCALE = 880, 480, 2
INK, BODY, ORANGE, LIGHT, TREE, TREE_LINE = "#23373B", "#4A5C60", "#EB811B", "#FAFAF7", "#DCE8D5", "#4F7A47"
fx, tx, rx, fp = [110, 330, 550, 770], [220, 440, 660], [715, 440, 165], [170, 270, 400, 490, 610, 720]
POSE_Y, PRIOR_Y, FEAT_Y, TREE_Y, RET_Y = 325, 205, 460, 140, 36
FWD_SIGHT = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (3, 2)]
RET_SIGHT = [(0, 2), (1, 2), (1, 1), (2, 1), (2, 0)]
FEAT = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (2, 2), (1, 3), (2, 3), (3, 3), (2, 4), (3, 4), (2, 5), (3, 5)]


def canvas():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100 * SCALE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)  # y down, as on the slide
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_alpha(0)
    return fig, ax


lw = lambda px: px * 72 / 100  # canvas px -> points  # noqa: E731


def line(ax, a, b, color, width, dash=None, z=1):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw(width), zorder=z, solid_capstyle="butt",
            dashes=[d / width for d in dash] if dash else (None, None))


def arrow(ax, a, b, z=2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=22, color=INK, lw=lw(4), zorder=z,
                                 shrinkA=0, shrinkB=0))


def label(ax, x, y, text, color, size):
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=size * 72 / 100, fontweight="medium", zorder=10)


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", transparent=True)
    plt.close(fig)


def pass1():
    fig, ax = canvas()
    for i, j in FWD_SIGHT:
        line(ax, (fx[i], POSE_Y), (tx[j], TREE_Y), BODY, 3, dash=(10, 8))
    for i, k in FEAT:
        line(ax, (fx[i], POSE_Y), (fp[k], FEAT_Y), ORANGE, 2.5)
    arrow(ax, (110, POSE_Y), (830, POSE_Y))
    for x in fx:
        line(ax, (x, PRIOR_Y + 14), (x, POSE_Y - 40), INK, 3)
        ax.add_patch(Rectangle((x - 14, PRIOR_Y - 14), 28, 28, fc=LIGHT, ec=INK, lw=lw(3), zorder=4))
    for x in fp:
        ax.add_patch(Circle((x, FEAT_Y), 12, fc=ORANGE, ec="none", zorder=4))
    for n, x in enumerate(fx, 1):
        ax.add_patch(Circle((x, POSE_Y), 40, fc=INK, ec="none", zorder=5))
        label(ax, x, POSE_Y, f"C{n}", LIGHT, 28)
    for n, x in enumerate(tx, 1):
        ax.add_patch(Circle((x, TREE_Y), 40, fc=TREE, ec=TREE_LINE, lw=lw(3), zorder=5))
        label(ax, x, TREE_Y, f"T{n}", INK, 28)
    save(fig, "pose_graph_pass1")


def return_pass():
    fig, ax = canvas()
    for i, j in RET_SIGHT:  # sightings end at the tree edge so they stay under pass 1's trees
        px, cx = rx[i], tx[j]
        d = math.hypot(px - cx, RET_Y - TREE_Y)
        end = (cx + (px - cx) / d * 42, TREE_Y + (RET_Y - TREE_Y) / d * 42)
        line(ax, (px, RET_Y), end, ORANGE, 4, dash=(10, 8))
    arrow(ax, (715, RET_Y), (110, RET_Y))
    for n, x in enumerate(rx, 9):
        ax.add_patch(Circle((x, RET_Y), 32, fc=INK, ec="none", zorder=5))
        label(ax, x, RET_Y, f"C{n}", LIGHT, 24)
    save(fig, "pose_graph_return")


if __name__ == "__main__":
    pass1()
    return_pass()
    print("written to", OUT)
