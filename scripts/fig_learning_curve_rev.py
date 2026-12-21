"""Figure 3 (Buildings revision): learning curves of K and RK on the layout-grouped split, seed 42.

Open markers: checkpoints at epochs 260 and 280, evaluated after the epoch-300 results had been seen.
x = target-domain training epochs (RK: fine-tuning epochs after R epoch 80, i.e. cumulative epoch - 80).
Default: one panel, geometric-validity rate (tau = 2%); --both adds (b) acceptance after correction (C). Values from results_rev/numbers_rev.json
(n = 1,000 generated plans per checkpoint, T = 1.0, top-k 40). Points without results are skipped and listed.
Usage: python scripts/fig_learning_curve_rev.py [--out results_rev/figs/fig_learning_curve_rev.png]
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

K_PTS = [(40, "korplan_ar_k_grp_s42_ep40"), (60, "korplan_ar_k_grp_s42_ep60"), (80, "korplan_ar_k_grp_s42_ep80"),
         (100, "korplan_ar_k_grp_s42_ep100"), (140, "korplan_ar_k_grp_s42_long_ep140"), (180, "korplan_ar_k_grp_s42_long_ep180"),
         (240, "korplan_ar_k_grp_s42_long_ep240"), (260, "korplan_ar_k_grp_s42_long_ep260"),
         (280, "korplan_ar_k_grp_s42_long_ep280"), (300, "korplan_ar_k_grp_s42_long_ep300")]
RK_PTS = [(40, "korplan_ar_rk_grp_s42_ep120"), (60, "korplan_ar_rk_grp_s42_ep140"), (80, "korplan_ar_rk_grp_s42_ep160"), (140, "korplan_ar_rk_grp_s42_long_ep220"),
          (100, "korplan_ar_rk_grp_s42_ep180"), (180, "korplan_ar_rk_grp_s42_long_ep260"), (240, "korplan_ar_rk_grp_s42_long_ep320"), (260, "korplan_ar_rk_grp_s42_long_ep340"),
          (280, "korplan_ar_rk_grp_s42_long_ep360"), (300, "korplan_ar_rk_grp_s42_long_ep380")]
LATE = {260, 280}      # evaluated after the epoch-300 results had been seen (open markers)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#222222", "#6b6b6b", "#e6e6e6"


def series(V, pts, key):
    xs, ys, miss = [], [], []
    for x, nm in sorted(pts):
        v = (V.get(nm) or {}).get(key)
        if isinstance(v, (int, float)): xs.append(x); ys.append(v)
        else: miss.append(nm)
    return xs, ys, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--numbers", default="results_rev/numbers_rev.json")
    ap.add_argument("--out", default="results_rev/figs/fig_learning_curve_rev.png")
    ap.add_argument("--both", action="store_true", help="two panels (validity and acceptance); default: validity only")
    a = ap.parse_args()
    V = json.load(open(a.numbers, encoding="utf-8"))["variants"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    if a.both:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
        panels = ((axes[0], "drawable_tau2", "(a) Geometrically valid plans (τ = 2%)"),
                  (axes[1], "accept_C_primary", "(b) Acceptance after correction"))
    else:                       # printed at 13.7 cm: figsize in inches = print size, so fonts print at their size
        fig, ax0 = plt.subplots(1, 1, figsize=(5.4, 2.6)); axes = [ax0]
        panels = ((ax0, "drawable_tau2", None),)
    missing = []; ymax = 0
    for ax, key, title in panels:
        for pts, col, mk, lab in ((K_PTS, BLUE, "o", "K"), (RK_PTS, ORANGE, "s", "RK")):
            xs, ys, miss = series(V, pts, key); missing += [f"{key}:{m}" for m in miss]
            if not xs: continue
            ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=0.8, zorder=3)
            lx = [(x, y) for x, y in zip(xs, ys) if x in LATE]
            if lx: ax.plot(*zip(*lx), ls="none", marker=mk, ms=4.5, mfc="white", mec=col, mew=1.1, zorder=4)
            ax.annotate(lab, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=8, fontweight="bold", color=INK)
            ymax = max(ymax, max(ys))
        ax.axvline(100, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
        if title: ax.set_title(title, fontsize=8, loc="left", color=INK)
        ax.set_xlabel("Target-domain training epochs", color=INK)
        ax.set_xticks([40, 80, 100, 140, 180, 240, 300]); ax.set_xlim(25, 325)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    axes[0].set_ylabel("% of 1,000 generated plans" if a.both else "Geometrically valid plans (%)", color=INK)
    top = 10 * (int(ymax // 10) + 1)
    axes[0].set_ylim(0, top)
    axes[0].text(102, top * 0.97, "end of the\nstandard schedule", fontsize=6.2, color=MUTED, va="top", ha="left")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(a.out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print("saved", a.out, "| missing:", missing or "none")


if __name__ == "__main__":
    main()
