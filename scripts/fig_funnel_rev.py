"""Data-selection flowchart (R1: 'provide a flowchart of data selection'; R2: exclusion reasons).
All counts are measured values (corpus manifests, results_rev/funnel_gate_breakdown.json, results_rev/build_grouped.log,
the RPLAN scan status behind data/splits/rplan_excluded.csv, data/splits/grouped_split_report.json[heldout_grouping])."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MAIN = ("#E8F0FB", "#2E5C9E"); EXC = ("#FBEDEA", "#B5483A"); SPLIT = ("#EAF6EC", "#2F7D3B")
UNIT_H, EXTRA = 6.1, 0.0    # inches per y-axis unit (bbox_inches='tight' crops the unused height)
FIG_W, FIG_H = 5.4, UNIT_H * (1 + EXTRA)   # drawn at the printed width (13.7 cm)


def lh(fs):                       # line height in axes units
    return fs * 1.32 / 72 / UNIT_H


def box(ax, x, ytop, w, lines, style, fs=7.2):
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
    """Simplified: counts per step and the total excluded at each step with a one-line reason;
    the breakdown of each exclusion is given in Section 3.1."""
    fig = plt.figure(figsize=(FIG_W, FIG_H)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(-EXTRA, 1)
    GAP, EFS = 0.034, 7.0
    xr, wr = 0.165, 0.30                                  # RPLAN column
    xk, wk = 0.52, 0.33                                   # target column
    xe, we = 0.85, 0.29                                   # exclusions
    ax.text(xr, 0.975, "Source: RPLAN", ha="center", fontsize=7.6, fontweight="bold")
    ax.text(0.68, 0.975, "Target: AI-Hub drawings", ha="center", fontsize=7.6, fontweight="bold")
    def side(ax2, x0, x1, yy):
        ax2.plot([x0, x1], [yy, yy], color="#999", lw=0.6, ls=(0, (2, 1.5)))
    # ---- RPLAN column
    _, b = box(ax, xr, 0.945, wr, ["80,788 plans"], MAIN)
    xa = 0.03
    _, eb = box(ax, xr + 0.02, b - GAP, wr - 0.04, ["Excluded: 59", "disconnected room", "or not converted"], EXC, fs=EFS)
    ax.plot([xa, xa], [b, b - GAP], color="#333", lw=0.8)
    side(ax, xa, xr + 0.02 - (wr - 0.04) / 2, (b - GAP + eb) / 2)
    arrow(ax, xa, b - GAP, xa, eb - GAP)
    _, b2 = box(ax, xr, eb - GAP, wr, ["80,729 serialized plans"], MAIN)
    # ---- target column (source counts and step breakdowns are in the text and Appendix B)
    _, y = box(ax, xk, 0.945, wk, ["39,117 apartment unit plans", "parsed from 33,998", "apartment drawings"], MAIN)
    def step(yy, kept, exc):
        he = len(exc) * lh(EFS) + 0.014
        span = max(GAP, he + 0.014); yt = yy - span
        arrow(ax, xk, yy, xk, yt); ym = (yy + yt) / 2
        box(ax, xe, ym + he / 2, we, exc, EXC, fs=EFS); side(ax, xk, xe - we / 2, ym)
        return box(ax, xk, yt, wk, kept, MAIN)[1]
    y = step(y, ["13,325 complete", "single-unit plans"], ["Not selected: 25,792", "would need human", "correction"])
    y = step(y, ["10,430 serialized plans"], ["Excluded: 2,895", "geometric gate 2,840", "serialization 55"])
    # ---- splits
    arrow(ax, xk, y, xk, y - GAP)
    _, y = box(ax, xk, y - GAP, wk, ["Identifier-based split", "train 9,397 · val. 492", "evaluation 541"], SPLIT)
    side_lines = ["Training: 2,324 after", "duplicates; 249 removed,", "186 merged (IoU ≥ 0.99)", "Evaluation: 269 removed", "(IoU ≥ 0.99 to validation)"]
    he = len(side_lines) * lh(EFS) + 0.014
    span = max(GAP, he + 0.014); t = y - span
    arrow(ax, xk, y, xk, t)
    box(ax, xe, (y + t) / 2 + he / 2, we, side_lines, EXC, fs=EFS)
    side(ax, xk, xe - we / 2, (y + t) / 2)
    t, y = box(ax, xk, t, wk, ["Layout-grouped split", "train 1,889 · val. 492", "evaluation 272"], SPLIT)
    # ---- RPLAN split aligned with the grouped split
    arrow(ax, xa, b2, xa, t)
    ax.text(xa + 0.014, (b2 + t) / 2, "pretraining data for model R", rotation=90, ha="center", va="center",
            fontsize=7.0, color="#333")
    box(ax, xr, t, wr, ["Record-level split", "train 72,555 · val. 4,104", "evaluation 4,070"], SPLIT)
    ylow = y - 0.012                       # crop the unused height below the last box
    ax.set_ylim(ylow, 1); fig.set_size_inches(FIG_W, UNIT_H * (1 - ylow))
    fig.savefig(out, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.03)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_funnel_rev.png")
