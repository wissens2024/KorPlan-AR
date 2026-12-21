"""Revised Figure 1 (R1: 'redraw Figure 1 to show training, inference, verification, correction, regeneration,
acceptance and stopping criteria'). Module numbering follows Section 3.3 of the manuscript: (1) input conditioning,
(2) autoregressive sequence generation, (3) structured floor-plan construction, (4) verification, (5) vector output,
(A) localized correction, (B) regeneration. Acceptance and stopping follow the revised protocol."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon as MPoly

W, H = 5.4, 3.3   # drawn at the printed width (13.7 cm), so font sizes are the printed sizes
C_TR = ("#F1F1F1", "#7A7A7A"); C_IN = ("#E8F0FB", "#2E5C9E"); C_VE = ("#FFF4E0", "#C07A12")
C_OK = ("#EAF6EC", "#2F7D3B"); C_BAD = ("#FBEDEA", "#B5483A")
FS = 7.4   # box titles; second lines FS - 0.5


def lh(fs): return fs * 1.3 / 72 / H


def box(ax, x, y, w, lines, st, fs=6.2, bold=True, h=None):
    n = len(lines); hh = h or (n * lh(fs) + 0.022)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - hh / 2), w, hh, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=st[0], ec=st[1], lw=0.85, zorder=2))
    for k, t in enumerate(lines):
        ax.text(x, y + ((n - 1) / 2 - k) * lh(fs), t, ha="center", va="center", zorder=3,
                fontsize=fs if (bold == "all" or (k == 0 and bold)) else fs - 0.5,
                fontweight="bold" if (bold == "all" or (k == 0 and bold)) else "normal")
    return x - w / 2, x + w / 2, y - hh / 2, y + hh / 2


def diamond(ax, x, y, w, h, lines, st, fs=5.9):
    ax.add_patch(MPoly([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                       fc=st[0], ec=st[1], lw=0.85, zorder=2))
    n = len(lines)
    for k, t in enumerate(lines):
        ax.text(x, y + ((n - 1) / 2 - k) * lh(fs), t, ha="center", va="center", fontsize=fs, zorder=3)


def arr(ax, p0, p1, color="#333", ls="-", rad=0.0, text=None, toff=(0, 0.012), tfs=5.8, tcolor=None):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=0.85, color=color, ls=ls, shrinkA=0,
                                                      shrinkB=0, mutation_scale=7,
                                                      connectionstyle=f"arc3,rad={rad}"), zorder=1)
    if text:
        ax.text((p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1], text, ha="center", va="center",
                fontsize=tfs, color=tcolor or color, zorder=4,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))


def poly(ax, pts, color="#333", ls="-", text=None, tpos=None, tcolor=None):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.85, ls=ls, zorder=1)
    arr(ax, pts[-2], pts[-1], color=color, ls=ls)
    if text:
        ax.text(tpos[0], tpos[1], text, ha="center", va="center", fontsize=5.8, color=tcolor or color, zorder=4,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))


def band(ax, y0, y1, label, fc):
    ax.add_patch(FancyBboxPatch((0.005, y0), 0.99, y1 - y0, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=fc, ec="none", zorder=0))
    ax.text(0.014, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=7.2, fontweight="bold",
            color="#444")


def main(out):
    """Simplified: the figure shows the flow, decisions and loops only; details are in Sections 3.2-3.3 and 4.2."""
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    LF = FS - 0.4   # arrow labels (7.0 pt)
    # ---------------- Training band
    band(ax, 0.75, 0.995, "Training", "#FAFAFA")
    r1, r2, bh = 0.905, 0.80, 0.066
    b1 = box(ax, 0.13, r1, 0.15, ["RPLAN"], C_TR, fs=FS, h=bh)
    b2 = box(ax, 0.36, r1, 0.15, ["Model R"], C_TR, fs=FS, h=bh)
    b3 = box(ax, 0.15, r2, 0.19, ["Korean plans"], C_TR, fs=FS, h=bh)
    b4 = box(ax, 0.62, r1, 0.25, ["Model RK (transfer)"], C_TR, fs=FS, h=bh)
    b5 = box(ax, 0.62, r2, 0.25, ["Model K (target only)"], C_TR, fs=FS, h=bh)
    arr(ax, (b1[1], r1), (b2[0], r1)); ax.text((b1[1] + b2[0]) / 2, r1 + 0.048, "pretrain", ha="center", va="center", fontsize=LF, color="#333")
    arr(ax, (b2[1], r1 + 0.012), (b4[0], r1 + 0.012)); ax.text((b2[1] + b4[0]) / 2, r1 + 0.048, "initialize", ha="center", va="center", fontsize=LF, color="#333")
    poly(ax, [(b3[1], r2), (0.455, r2), (0.455, r1 - 0.016), (b4[0], r1 - 0.016)])
    ax.text(0.445, (r1 + r2) / 2, "fine-tune", ha="right", va="center", fontsize=LF, color="#333")
    arr(ax, (b3[1], r2), (b5[0], r2))
    ax.text(0.30, r2 - 0.012, "train", ha="center", va="top", fontsize=LF, color="#333")
    # ---------------- Inference band
    band(ax, 0.545, 0.74, "Inference", "#F5F8FD")
    yi = 0.635
    i1 = box(ax, 0.19, yi, 0.22, ["(1) Conditioning", "tokens"], C_IN, fs=FS, bold="all")
    i2 = box(ax, 0.62, yi, 0.25, ["(2) Autoregressive", "generation"], C_IN, fs=FS, bold="all")
    i3 = box(ax, 0.885, yi, 0.19, ["(3) Typed", "vector graph"], C_IN, fs=FS, bold="all")
    arr(ax, (i1[1], yi), (i2[0], yi))
    arr(ax, (i2[1], yi), (i3[0], yi))
    arr(ax, (0.62, b5[2]), (0.62, i2[3]), color="#7A7A7A")
    ax.text(0.632, (b5[2] + i2[3]) / 2, "RK or K", ha="left", va="center", fontsize=LF, color="#555")
    # ---------------- Verification band
    band(ax, 0.01, 0.535, "Verification and correction", "#FFFBF3")
    yv, yr, yb = 0.425, 0.245, 0.085
    v1 = box(ax, 0.19, yv, 0.25, ["(4a) Geometric", "verification"], C_VE, fs=FS, bold="all")
    d1 = (0.19, yr)
    diamond(ax, *d1, 0.21, 0.15, ["geometrically", "valid?"], C_VE, fs=FS - 0.4)
    v2 = box(ax, 0.48, yr, 0.2, ["(4b) Rule", "verification"], C_VE, fs=FS, bold="all")
    a1 = box(ax, 0.48, yv, 0.2, ["(A) Localized", "correction"], C_VE, fs=FS, bold="all")
    d2 = (0.70, yr)
    diamond(ax, *d2, 0.15, 0.15, ["L12, L3", "pass?"], C_VE, fs=FS - 0.4)
    ok = box(ax, 0.895, yr, 0.17, ["Accepted", "plan"], C_OK, fs=FS, bold="all")
    rg = box(ax, 0.19, yb, 0.25, ["(B) Regeneration"], C_BAD, fs=FS, h=bh)
    poly(ax, [(0.885, i3[2]), (0.885, 0.51), (0.19, 0.51), (0.19, v1[3])])
    arr(ax, (0.19, v1[2]), (0.19, d1[1] + 0.075))
    arr(ax, (d1[0] + 0.105, d1[1]), (v2[0], d1[1])); ax.text(0.34, d1[1] + 0.03, "yes", ha="center", va="center", fontsize=LF, color="#333")
    arr(ax, (0.19, d1[1] - 0.075), (0.19, rg[3])); ax.text(0.205, (d1[1] - 0.075 + rg[3]) / 2, "no", ha="left", va="center", fontsize=LF, color="#333")
    arr(ax, (v2[1], d2[1]), (d2[0] - 0.075, d2[1]))
    arr(ax, (d2[0] + 0.075, d2[1]), (ok[0], d2[1])); ax.text((d2[0] + 0.075 + ok[0]) / 2, d2[1] + 0.03, "yes", ha="center", va="center", fontsize=LF, color="#333")
    poly(ax, [(d2[0], d2[1] + 0.075), (d2[0], yv), (a1[1], yv)])
    ax.text(d2[0] + 0.012, (d2[1] + 0.075 + yv) / 2, "no (first)", ha="left", va="center", fontsize=LF, color="#333")
    arr(ax, (0.48, a1[2]), (0.48, v2[3]))
    ax.text(0.492, (a1[2] + v2[3]) / 2, "re-verify", ha="left", va="center", fontsize=LF, color="#333")
    poly(ax, [(d2[0], d2[1] - 0.075), (d2[0], yb), (rg[1], yb)], color=C_BAD[1])
    ax.text(0.50, yb + 0.018, "no (after correction)", ha="center", va="bottom", fontsize=LF, color=C_BAD[1])
    poly(ax, [(rg[0], yb), (0.036, yb), (0.036, yi), (i1[0], yi)], color=C_BAD[1])
    ax.text(0.047, 0.505, r"until accepted or $n = B_{\mathrm{max}}$", rotation=90, ha="left", va="top",
            fontsize=LF, color=C_BAD[1])
    fig.savefig(out, dpi=400, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_pipeline_rev.png")
