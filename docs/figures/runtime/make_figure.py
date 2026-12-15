"""Report figure: runtime of the live pipeline on the Jetson Orin (15 W), flight 0011SET, scalable version.
One IEEE column wide (3.5 in) with 6.8 pt text: include it at \\columnwidth, unscaled.

Mean work per mapped capture on each thread, and per loop-closure check (once per pass), against a 1 s capture
interval.

Data: the Orin run's timing records (runtime/frontend_events.json, mapper_events.json), copied to data/runtime/
from results_jetson_20261130_2020/scalable_0011SET. Run from the TRAIL root:
    python docs/figures/runtime/make_figure.py [run folder]
-> docs/figures/runtime/runtime_orin.pdf and .png
"""
import json
import sys
from pathlib import Path as FsPath

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path  # noqa: E402

RUN = FsPath(sys.argv[1] if len(sys.argv) > 1 else FsPath(__file__).parent / "data")
OUT = FsPath(__file__).parent / "runtime_orin"

# reference palette (light), categorical slots 1-4 in order; gray = other CPU work (not a series)
DET, CONS, CROSS, BA, OTHER = "#257de0", "#f47230", "#00b894", "#f2a600", "#b3b3b3"
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
FS = 6.8  # pt, as printed: the figure is drawn at the IEEE column width (3.5 in) and placed at \columnwidth
COL_W = 3.5  # in

plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": FS, "axes.edgecolor": AXIS,
                     "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0, "axes.labelcolor": INK2,
                     "pdf.fonttype": 42})


def load(run):
    fe = json.loads((run / "runtime/frontend_events.json").read_text())
    me = json.loads((run / "runtime/mapper_events.json").read_text())
    return fe, me


def stats(fe, me):
    """Means over mapped (on-transect) captures, in s."""
    ev = fe["events"]
    caps = {e["name"]: e for e in ev if e["kind"] == "capture"}
    cons, cross = {}, {}
    for e in ev:
        d = {"consecutive": cons, "cross": cross}.get(e["kind"])
        if d is not None:
            d[e["b"]] = d.get(e["b"], 0.0) + e["t1"] - e["t0"]
    mapped = [n for n, c in caps.items() if c["mapping"]]
    step = {n: caps[n]["t1"] - caps[n]["t0"] for n in mapped}
    reg = [n for n in mapped if not caps[n]["keyframe"]]
    kf = [n for n in mapped if caps[n]["keyframe"]]
    mean = lambda d, ns: float(np.mean([d.get(n, 0.0) for n in ns]))  # noqa: E731
    prep = float(np.mean([e["t1"] - e["t0"] for e in fe["prep_events"] if e["name"] in step]))
    post = float(np.mean([e["t1"] - e["t0"] for e in fe["post_events"] if e["name"] in step]))
    mcap = [e for e in me["events"] if e["kind"] == "capture"]
    wba = np.array(me["stage_ms"]["window_ba_ms"], float) / 1000
    msg = float(np.mean([e["ms"] for e in mcap])) / 1000
    closed = [c for c in me["closures"] if c["trigger"].startswith("end of line") and c["closed"]]
    cl_ba = float(np.mean([c["trial_ms"] + c["full_ba_ms"] for c in closed])) / 1000
    cl_all = float(np.mean([c["ms"] for c in closed])) / 1000
    return dict(
        reg=[(mean(step, reg), DET), (mean(cons, reg), CONS)],
        kf=[(mean(step, kf), DET), (mean(cons, kf), CONS), (mean(cross, kf), CROSS)],
        prep=[(prep, OTHER)], post=[(post, OTHER)],
        mapper=[(float(wba.mean()), BA), (msg - float(wba.mean()), OTHER)],
        closure=[(cl_ba, BA), (cl_all - cl_ba, OTHER)],
        n=dict(reg=len(reg), kf=len(kf), closed=len(closed)))


def data_per_point(ax):
    """Data units per typographic point along x and y (call after the limits and figure size are set)."""
    bb = ax.get_position()
    W, H = ax.figure.get_size_inches()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return (x1 - x0) / (bb.width * W * 72), (y1 - y0) / (bb.height * H * 72)


def end_rounded(a, b, y0, y1, rx, ry):
    """Rectangle [a, b] x [y0, y1] with only its right-hand corners rounded (radii rx, ry in data units)."""
    rx, ry = min(rx, (b - a) / 2), min(ry, (y1 - y0) / 2)
    verts = [(a, y0), (b - rx, y0), (b, y0), (b, y0 + ry), (b, y1 - ry), (b, y1), (b - rx, y1), (a, y1), (a, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CLOSEPOLY]
    return Path(verts, codes)


def hbar(ax, y, segs, h, total_label=None, r_pt=1.6, gap_pt=1.2):
    """Stacked horizontal bar from x = 0: a surface gap between segments, square at the baseline, rounded data end."""
    dx, dy = data_per_point(ax)
    g = gap_pt * dx
    x = 0.0
    n = len(segs)
    for k, (w, col) in enumerate(segs):
        a = x + (g / 2 if k else 0.0)
        b = x + w - (g / 2 if k < n - 1 else 0.0)
        if k == n - 1:
            ax.add_patch(PathPatch(end_rounded(a, b, y - h / 2, y + h / 2, r_pt * dx, r_pt * dy), fc=col, ec="none"))
        else:
            ax.add_patch(Rectangle((a, y - h / 2), b - a, h, fc=col, ec="none"))
        x += w
    if total_label:  # on a surface-coloured box, so a reference line behind it does not cut through the text
        ax.annotate(total_label, (x, y), xytext=(2.5, 0), textcoords="offset points", va="center", ha="left",
                    color=INK, zorder=3, bbox=dict(fc=SURF, ec="none", pad=0.6))
    return x


ROW_LABELS = ["Prep (CPU)", "Main (GPU): regular", "Main (GPU): keyframe", "Post (CPU)", "Per capture",
              "Loop closure"]
ROW_Y = [6.15, 5.15, 4.15, 3.15, 1, 0]
HEADERS = [("Front-end process", 7.1), ("Mapper process (CPU)", 1.95)]  # rows of their own, from the figure's left edge
PAD_PT = 3.0  # gap between the row labels and the bars
XMAX = 1.4


def panel_bars(ax, s):
    rows = list(zip(ROW_LABELS, [s[k] for k in ("prep", "reg", "kf", "post", "mapper", "closure")], ROW_Y))
    h = 0.78
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.55, 7.6)
    for label, segs, y in rows:
        tot = sum(w for w, _ in segs)
        hbar(ax, y, segs, h, f"{tot:.2f} s")
    ax.axvline(1.0, color=INK2, lw=0.8, zorder=0.8)  # above the grid (0.5), below the bars (1)
    ax.annotate("1 s per capture (1 Hz)", (1.0, HEADERS[0][1]), xytext=(-3, 0), textcoords="offset points",
                ha="right", va="center", color=INK2, zorder=3)
    for text, y in HEADERS:  # on a surface-coloured box where it runs over the x = 0 grid line
        ax.annotate(text, (0, y), xycoords=("figure fraction", "data"), xytext=(1, 0), textcoords="offset points",
                    ha="left", va="center", color=INK, fontweight="bold", zorder=3,
                    bbox=dict(fc=SURF, ec="none", pad=0.4))
    ax.set_yticks(ROW_Y, ROW_LABELS)
    ax.set_xticks(np.arange(0, XMAX + 0.01, 0.2))
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("mean time (s)", labelpad=1.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=PAD_PT)
    ax.tick_params(axis="x", pad=2)


def main():
    fe, me = load(RUN)
    s = stats(fe, me)
    # layout in inches: legend (2 rows) | x ticks + label | bars | top margin; label column as wide as its text
    leg_h, axis_h, plot_h, top_h, right_w = 0.31 * FS / 8, 0.32 * FS / 8, 1.25, 0.02, 0.06  # text bands scale with FS
    H = leg_h + axis_h + plot_h + top_h
    fig = plt.figure(figsize=(COL_W, H))
    r = fig.canvas.get_renderer()
    labels = [fig.text(0, 0, t) for t in ROW_LABELS]
    left_w = max(t.get_window_extent(r).width for t in labels) / fig.dpi + PAD_PT / 72 + 0.02
    for t in labels:
        t.remove()
    panel_bars(fig.add_axes([left_w / COL_W, (leg_h + axis_h) / H, (COL_W - left_w - right_w) / COL_W, plot_h / H]), s)
    # two rows, filled column by column: the front end's GPU work on top, BA and other CPU work below; the text
    # size steps down from FS only if the three columns do not fit the column width
    handles = [Patch(fc=DET, label="features + crowns"), Patch(fc=BA, label="bundle adjustment"),
               Patch(fc=CONS, label="consecutive matching"), Patch(fc=OTHER, label="other CPU work"),
               Patch(fc=CROSS, label="cross-line matching")]
    for fs in (FS, 0.94 * FS, 0.88 * FS):
        leg = fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=fs, handlelength=0.9,
                         handleheight=0.9, handletextpad=0.35, columnspacing=1.0, labelspacing=0.3, borderpad=0.2,
                         bbox_to_anchor=(0.5, 0.0), labelcolor=INK, borderaxespad=0.0)
        if leg.get_window_extent(r).width <= fig.bbox.width - 2:
            break
        leg.remove()
    print(f"legend at {fs} pt; figure {COL_W} x {H:.2f} in")
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, facecolor=SURF)
    print(json.dumps({k: (v if k == "n" else [round(w, 3) for w, _ in v]) for k, v in s.items()}, indent=1))
    print(f"-> {OUT}.pdf / .png")


if __name__ == "__main__":
    main()
