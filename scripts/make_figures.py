"""Regenerate Figs. 1-3 of the report from results/*.csv into figures/.
Usage: python scripts/make_figures.py"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = os.path.join(ROOT, "results"); OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
FROZEN = "authors' code: lowest val loss, patience 10, max 50 ep"
main = pd.read_csv(os.path.join(RES, "per_seed_main.csv")); rng = np.random.RandomState(0)
def strip(ax, rows, color_of, xlab):
    for i, (name, v) in enumerate(rows):
        v = np.asarray(v, float); y = len(rows) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=16, color=color_of(name), edgecolor="white", linewidth=0.6, zorder=3)
        m, s = v.mean(), v.std(ddof=1)
        ax.plot([m - s, m + s], [y - 0.3, y - 0.3], color=INK, lw=1.2); ax.plot([m, m], [y - 0.38, y - 0.22], color=INK, lw=1.6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_xlabel(xlab); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
def save(fig, name): fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=200); print("wrote figures/" + name)

# Fig. 1
order = ["LightCDC (frozen)", "LightCDC (scratch)", "ShuffleNetV2-0.5 + linear", "EfficientNet-B0 + linear", "MobileNetV2 + linear", "GoogLeNet + linear"]
rows = [(m, main[(main.model == m) & ((main.protocol == FROZEN) | (m != "LightCDC (frozen)"))].sort_values("seed").accuracy.values) for m in order]
fig, ax = plt.subplots(figsize=(6.3, 2.7))
strip(ax, rows, lambda n: BLUE, "Test accuracy on the 2,000-image CDC test set (%), higher is better")
for x, lab, ha, dx in [(89.44, "paper 89.44", "left", 0.08), (88.65, "paper, with TL 88.65", "right", -0.08)]:
    ax.axvline(x, color=INK2, ls=(0, (3, 2)), lw=0.9); ax.text(x + dx, 5.6, lab, ha=ha, va="bottom", color=INK2, fontsize=7)
ax.set_xlim(80.3, 90.6); ax.set_ylim(-0.6, 5.95); fig.tight_layout(); save(fig, "fig1_main")

# Fig. 2 (sensitivity)
sv = pd.read_csv(os.path.join(RES, "sensitivity_6F.csv"))
PLR = {0.1: 87.80, 0.01: 88.15, 0.001: 88.65, 0.0001: 87.95}; PBS = {8: 88.40, 16: 88.40, 32: 88.50, 64: 88.65, 128: 88.30}   # Islam et al. 2025, Tables 7 and 9 (with TL)
LR = {k: g.accuracy.values for k, g in sv[sv.batch_size == 64].groupby("learning_rate")}
BS = {k: g.accuracy.values for k, g in sv[sv.learning_rate == 0.001].groupby("batch_size")}
BS[64] = LR[0.001]
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
for ax, D, P, xl, base in [(axs[0], LR, PLR, "Learning rate (batch size 64), log scale", 10), (axs[1], BS, PBS, "Batch size (learning rate 0.001), log scale", 2)]:
    xs = sorted(D); m = [np.mean(D[x]) for x in xs]; s = [np.std(D[x], ddof=1) for x in xs]
    for x in xs: ax.scatter([x] * len(D[x]), D[x], s=12, color=BLUE, alpha=0.55, edgecolor="none", zorder=3)
    ax.errorbar(xs, m, yerr=s, color=BLUE, lw=2, marker="o", ms=4, capsize=2, label="this work, mean ± SD (3 seeds)", zorder=4)
    ax.plot(xs, [P[x] for x in xs], color=INK2, ls=(0, (3, 2)), lw=1, marker="o", mfc="white", ms=4, label="paper, with TL (single run)")
    ax.set_xscale("log", base=base); ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x in xs]); ax.minorticks_off()
    ax.set_xlabel(xl); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("Test accuracy (%)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7.5, loc="upper center", ncol=2)
fig.tight_layout(rect=(0, 0, 1, 0.9)); save(fig, "fig2_sensitivity")

# Fig. 3 (label-noise interventions)
cl = pd.read_csv(os.path.join(RES, "cl_interventions.csv")); base = cl[cl.condition == "Baseline (all labels)"].sort_values("seed").accuracy.values
conds = [c for c in cl.condition.unique() if not c.startswith("Baseline")]
rows = [(c, cl[cl.condition == c].sort_values("seed").accuracy.values - base) for c in conds]
fig, ax = plt.subplots(figsize=(6.3, 2.6))
strip(ax, rows, lambda n: ORANGE if n.startswith("Random") else BLUE, "Change in test accuracy vs. baseline, same seed (percentage points)")
ax.axvline(0, color=INK2, lw=0.9)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, label="uses CL flags"), Line2D([], [], marker="o", ls="", color=ORANGE, label="random control")], loc="lower right", frameon=False, fontsize=7.5)
fig.tight_layout(); save(fig, "fig3_cl")
