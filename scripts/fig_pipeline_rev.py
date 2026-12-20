"""Revised Figure 1 (R1: 'redraw Figure 1 to show training, inference, verification, correction, regeneration,
acceptance and stopping criteria'). Module numbering follows Section 3.3 of the manuscript: (1) input conditioning,
(2) autoregressive sequence generation, (3) structured floor-plan construction, (4) verification, (5) vector output,
(A) localized correction, (B) regeneration. Acceptance and stopping follow the revised protocol."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon as MPoly

W, H = 7.2, 4.7
C_TR = ("#F1F1F1", "#7A7A7A"); C_IN = ("#E8F0FB", "#2E5C9E"); C_VE = ("#FFF4E0", "#C07A12")
C_OK = ("#EAF6EC", "#2F7D3B"); C_BAD = ("#FBEDEA", "#B5483A")


def lh(fs): return fs * 1.3 / 72 / H


def box(ax, x, y, w, lines, st, fs=6.2, bold=True, h=None):
    n = len(lines); hh = h or (n * lh(fs) + 0.022)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - hh / 2), w, hh, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=st[0], ec=st[1], lw=0.85, zorder=2))
    for k, t in enumerate(lines):
        ax.text(x, y + ((n - 1) / 2 - k) * lh(fs), t, ha="center", va="center", zorder=3,
                fontsize=fs if (k == 0 and bold) else fs - 0.5, fontweight="bold" if (k == 0 and bold) else "normal")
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
    ax.text(0.014, (y0 + y1) / 2, label, rotation=90, ha="center", va="center", fontsize=6.8, fontweight="bold",
            color="#444")


def main(out):
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    # ---------------- Training band
    band(ax, 0.775, 0.995, "Training", "#FAFAFA")
    b1 = box(ax, 0.12, 0.93, 0.17, ["RPLAN", "72,555 serialized plans", "(rooms, coordinates)"], C_TR)
    b2 = box(ax, 0.335, 0.93, 0.19, ["Model R", "decoder-only Transformer", "77.6M parameters, 80 epochs"], C_TR)
    b3 = box(ax, 0.12, 0.83, 0.18, ["Korean apartment plans", "grouped training split", "+ doors, windows, entrance"], C_TR)
    b4 = box(ax, 0.575, 0.93, 0.21, ["Model RK (transfer)", "initialised from R, fine-tuned", "to epoch 180"], C_TR)
    b5 = box(ax, 0.575, 0.83, 0.21, ["Model K (control)", "random initialisation", "100 epochs, checkpoint epoch 80"], C_TR)
    arr(ax, (b1[1], 0.93), (b2[0], 0.93), text="pretrain", toff=(0, 0.014))
    arr(ax, (b2[1], 0.93), (b4[0], 0.93), text="initialise", toff=(0, 0.014))
    poly(ax, [(b3[1], 0.83), (0.44, 0.83), (0.44, 0.905), (b4[0], 0.905)])
    arr(ax, (b3[1], 0.83), (b5[0], 0.83), text="fine-tune / train", toff=(0.07, 0.0))
    box(ax, 0.84, 0.88, 0.25, ["Shared across models", "unified 520-token vocabulary", "128 × 128 coordinate grid",
                               "room-permutation augmentation (p = 0.5)", "same split, seeds 42–46"], ("#FFFFFF", "#9A9A9A"), fs=5.9)
    # ---------------- Inference band
    band(ax, 0.565, 0.765, "Inference", "#F5F8FD")
    i1 = box(ax, 0.115, 0.665, 0.17, ["(1) Input conditioning", "scope, housing type,", "schema, dwelling units"], C_IN)
    i2 = box(ax, 0.36, 0.665, 0.23, ["(2) Autoregressive generation", "constrained decoding: grammar,", "references, cycle closure,",
                                       "orthogonal next edge", "T = 1.0, top-k = 40"], C_IN)
    i3 = box(ax, 0.62, 0.665, 0.21, ["(3) Floor-plan construction", "token sequence → typed vector", "graph: room polygons, doors,",
                                     "windows, open boundaries"], C_IN)
    arr(ax, (i1[1], 0.665), (i2[0], 0.665))
    arr(ax, (i2[1], 0.665), (i3[0], 0.665))
    poly(ax, [(0.575, 0.805), (0.575, 0.79), (0.36, 0.79), (0.36, i2[3])], color="#7A7A7A", text="RK or K", tpos=(0.47, 0.79))
    box(ax, 0.87, 0.665, 0.2, ["Stopping rule", "count candidates n", "stop at the first accepted plan", "or when n = B_max"],
        ("#FFFFFF", "#2E5C9E"), fs=5.9)
    # ---------------- Verification band
    band(ax, 0.01, 0.555, "Verification, correction and acceptance", "#FFFBF3")
    v1 = box(ax, 0.205, 0.405, 0.31, ["(4a) Geometric verification", "closed room cycles · no self-intersection",
                                   "overlap < 0.25 · footprint fill, convexity",
                                   "single connected footprint at τ = 2% of plan size"], C_VE)
    d1 = (0.205, 0.235)
    diamond(ax, *d1, 0.2, 0.11, ["drawable?"], C_VE)
    v2 = box(ax, 0.52, 0.235, 0.25, ["(4b) Rule verification (scale-free)", "L12 every habitable room has a window",
                                    "or opens to a balcony with a window", "L3 every room reachable from the entrance",
                                    "through doors or open boundaries"], C_VE)
    a1 = box(ax, 0.52, 0.42, 0.25, ["(A) Localized correction", "window on the longest exterior edge,",
                                      "or door to a balcony with a window;", "doors to reach unreached rooms;",
                                      "room geometry unchanged"], C_VE)
    d2 = (0.755, 0.235)
    diamond(ax, *d2, 0.13, 0.11, ["L12 and L3", "pass?"], C_VE)
    ok = box(ax, 0.91, 0.235, 0.15, ["Accepted plan", "(5) vector output", "SVG / DXF", "+ verification report"], C_OK)
    rg = box(ax, 0.205, 0.075, 0.31, ["(B) Regeneration", "discard the candidate; draw a new sequence",
                                   "under the same conditioning (n ← n + 1)"], C_BAD, fs=6.0)
    poly(ax, [(0.62, i3[2]), (0.62, 0.535), (0.205, 0.535), (0.205, v1[3])])
    arr(ax, (0.205, v1[2]), (0.205, d1[1] + 0.055))
    arr(ax, (d1[0] + 0.1, d1[1]), (v2[0], d1[1]), text="yes", toff=(0, 0.013))
    arr(ax, (0.205, d1[1] - 0.055), (0.205, rg[3]), text="no", toff=(0.018, 0))
    arr(ax, (v2[1], d2[1]), (d2[0] - 0.065, d2[1]))
    arr(ax, (d2[0] + 0.065, d2[1]), (ok[0], d2[1]), text="yes", toff=(0, 0.03))
    poly(ax, [(d2[0], d2[1] + 0.055), (d2[0], 0.42), (a1[1], 0.42)], text="no (first check)", tpos=(0.755, 0.35))
    arr(ax, (0.52, a1[2]), (0.52, v2[3]), text="re-verify once", toff=(0.05, 0))
    poly(ax, [(d2[0], d2[1] - 0.055), (d2[0], 0.075), (rg[1], 0.075)], color=C_BAD[1], text="no (after correction)",
         tpos=(0.6, 0.075))
    poly(ax, [(rg[0], 0.075), (0.032, 0.075), (0.032, 0.665), (i1[0], 0.665)], color=C_BAD[1])
    ax.text(0.91, 0.125, "Area rules (L4 bedroom ≥ 7 m²,\nL5 dwelling, L6 refuge) need a\nmetric scale: reported only as a\n"
            "sensitivity analysis over assumed\nareas of 59–114 m²", ha="center", va="top", fontsize=5.5, color="#555",
            linespacing=1.25)
    fig.savefig(out, dpi=300, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fig_pipeline_rev.png")
