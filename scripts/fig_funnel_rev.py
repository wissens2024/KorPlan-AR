"""Data-selection flowchart (R1: 'provide a flowchart of data selection'; R2: exclusion reasons).
All counts are measured values (corpus manifests, results_rev/funnel_gate_breakdown.json,
results_rev/build_grouped.log, the RPLAN scan status behind data/splits/rplan_excluded.csv)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MAIN = ("#E8F0FB", "#2E5C9E"); EXC = ("#FBEDEA", "#B5483A"); SPLIT = ("#EAF6EC", "#2F7D3B")
FIG_W, FIG_H = 7.2, 7.6


def lh(fs):                       # line height in axes units
    return fs * 1.32 / 72 / FIG_H


def box(ax, x, ytop, w, lines, style, fs=6.4):
    """Draw a box whose top edge is at ytop; first line bold. Returns (ytop, ybottom)."""
    n = len(lines); h = n * lh(fs) + 0.014
    fc, ec = style
    ax.add_patch(FancyBboxPatch((x - w / 2, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=fc, ec=ec, lw=0.8))
    for k, t in enumerate(lines):
        ax.text(x, ytop - 0.007 - (k + 0.5) * lh(fs), t, ha="center", va="center",
                fontsize=fs if k == 0 else fs - 0.5, fontweight="bold" if k == 0 else "normal")
    return ytop, ytop - h


def arrow(ax, x0, y0, x1, y1, color="#333", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))


def side(ax, x0, x1, y):
    ax.plot([x0, x1], [y, y], color="#999", lw=0.6, ls=(0, (2, 1.5)))


def main(out):
    fig = plt.figure(figsize=(FIG_W, FIG_H)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    GAP = 0.03
    # ---------------- RPLAN column (x 0.01-0.31)
    xr, wr = 0.17, 0.30
    ax.text(xr, 0.978, "Source: RPLAN", ha="center", fontsize=7.5, fontweight="bold")
    _, b = box(ax, xr, 0.955, wr, ["80,788 plans", "raster room-category and", "boundary labels"], MAIN)
    xa = 0.035                                            # flow arrow on the left edge, exclusions to its right
    _, eb = box(ax, xr + 0.017, b - GAP, wr - 0.034 - 0.0, ["Excluded: 59 (0.07%)", "20 with an isolated, doorless room",
                                                            "39 skipped by the June 2026 converter", "(IDs listed in the data statement)"],
                EXC, fs=6.1)
    ax.plot([xa, xa], [b, b - GAP], color="#333", lw=0.8)
    side(ax, xa, xr + 0.017 - (wr - 0.034) / 2, (b - GAP + eb) / 2)
    t2 = eb - GAP
    arrow(ax, xa, b - GAP, xa, t2)
    _, b2 = box(ax, xr, t2, wr, ["80,729 serialized plans", "6.8 rooms per plan"], MAIN)
    # ---------------- Korean column
    xk, wk = 0.505, 0.31; xe, we = 0.835, 0.32
    ax.text(0.66, 0.978, "Target: AI-Hub Architectural Drawing Data", ha="center", fontsize=7.5, fontweight="bold")
    y = 0.955
    _, y = box(ax, xk, y, wk, ["48,033 drawings (43,219 released)", "raster images with bounding-box", "and segmentation annotations"], MAIN)
    for lines in (["41,556 floor plans"], ["33,998 apartment floor plans"]):
        arrow(ax, xk, y, xk, y - GAP + 0.008); _, y = box(ax, xk, y - GAP + 0.008, wk, lines, MAIN)
    # exclusions are drawn beside the arrow that leads to the next kept stage
    def step(y, kept, exc, exc_fs=6.1, gap=None):
        g = gap or GAP
        ne = len(exc); he = ne * lh(exc_fs) + 0.014
        span = max(g, he + 0.012)
        yt = y - span
        arrow(ax, xk, y, xk, yt)
        ym = (y + yt) / 2
        box(ax, xe, ym + he / 2, we, exc, EXC, fs=exc_fs)
        side(ax, xk, xe - we / 2, ym)
        return box(ax, xk, yt, wk, kept, MAIN)[1]
    y = step(y, ["13,325 complete single-unit plans", "correctable by the automated pipeline", "without human correction"],
             ["Not selected: 20,673", "would need human correction", "(merged or partial units, unresolved", "room roles, entrance errors)"])
    y = step(y, ["10,485 plans after the geometric gate", "vector conversion, snapping,", "collinear-vertex clean-up"],
             ["Excluded: 2,840", "invalid room polygon 1,552", "core rooms not connected 1,280", "room overlap ≥ 5%: 8"])
    y = step(y, ["10,430 serialized plans", "14.4 room entities per plan"],
             ["Excluded: 55", "more than 25 rooms 37", "failed validation 17 · more than one entrance 1"])
    # splits
    arrow(ax, xk, y, xk, y - GAP)
    t, y = box(ax, xk, y - GAP, wk, ["Identifier-hash split (submitted)", "train 9,397 · validation 492", "evaluation 541"], SPLIT)
    box(ax, xe, t, we, ["≈2,700 distinct layouts", "461 of 541 evaluation plans", "have a copy in training"], EXC, fs=6.1)
    side(ax, xk + wk / 2, xe - we / 2, (t + y) / 2)
    arrow(ax, xk, y, xk, y - GAP)
    t, y = box(ax, xk, y - GAP, wk, ["Layout-deduplicated training set", "2,324 plans, one per identical-drawing group;",
                                    "groups with a held-out copy removed"], SPLIT)
    arrow(ax, xk, y, xk, y - GAP)
    t, y = box(ax, xk, y - GAP, wk, ["Grouped split (revised main protocol)", "train 1,889 · validation 492 · evaluation 541",
                                    "no training plan with label IoU ≥ 0.99", "to any validation or evaluation plan"], SPLIT)
    box(ax, xe, t, we, ["Near-duplicate clustering", "(label IoU ≥ 0.99, 8 dihedral variants)", "249 plans in clusters near held-out plans removed",
                        "186 within-train near-copies merged"], EXC, fs=6.1)
    side(ax, xk + wk / 2, xe - we / 2, (t + y) / 2)
    yg = (t + y) / 2
    # RPLAN split box aligned with the grouped split
    arrow(ax, xa, b2, xa, t)
    ax.text(xa - 0.012, (b2 + t) / 2, "pretraining data (model R)", rotation=90, ha="center", va="center", fontsize=6, color="#333")
    tr, br = box(ax, xr + 0.01, t, wr - 0.02, ["Record-level split", "train 72,555 · validation 4,104", "evaluation 4,070"], SPLIT)
    arrow(ax, xr + 0.01 + (wr - 0.02) / 2, (tr + br) / 2, xk - wk / 2, yg, color=SPLIT[1], ls=(0, (3, 1.5)))
    ax.text((xr + wr / 2 + xk - wk / 2) / 2 + 0.003, br - 0.012, "R initialises\nRK", ha="center", va="top", fontsize=6, color=SPLIT[1])
    ax.text(0.5, y - 0.04, "In each protocol, K (target only) and RK (RPLAN-initialised) are trained on the same Korean training set.\n"
            "Validation plans are used for threshold calibration and rule validation; evaluation plans are not used for training or selection.",
            ha="center", va="top", fontsize=6.2, color="#333", linespacing=1.3)
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_funnel_rev.png")
