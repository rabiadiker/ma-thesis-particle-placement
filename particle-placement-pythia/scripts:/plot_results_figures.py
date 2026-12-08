"""plot_results_figures.py: Draws Figures 2 and 3 from the result files; all values are plotted as they are in the CSV files.

Usage: python scripts/plot_results_figures.py
Requires: pandas, matplotlib
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "human_vs_pythia"
OUT = ROOT / "results" / "visuals"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#2A6BB8", "#C2702E"
INK, GRID = "#222222", "#DDDDDD"
_names = {f.name for f in font_manager.fontManager.ttflist}
FONT = "Times New Roman" if "Times New Roman" in _names else "Liberation Serif"
FS = 12

plt.rcParams.update({"font.family": FONT, "font.size": FS, "mathtext.fontset": "stix",
                     "axes.edgecolor": "#333333", "axes.linewidth": 0.8,
                     "xtick.color": "#333333", "ytick.color": "#333333",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig)


t = pd.read_csv(SRC / "12_constraint_model.csv")
get = lambda m, c, col: t[(t.model == m) & (t.constraint == c)][col].iloc[0]

ORDER = ["object length (per word)", "compositional (vs. non-compositional)",
         "definite (vs. indefinite)", "concrete (vs. non-concrete)"]      # row names in the CSV
NAMES = ["Object length\n(per additional word)", "Compositional\n(vs. non-compositional)",
         "Definite\n(vs. indefinite)", "Concrete\n(vs. nonconcrete)"]
MODELS = [("A: corpus data", "Human corpus data", BLUE, "o"), ("B: Pythia", "Model", ORANGE, "s")]

fig = plt.figure(figsize=(6.3, 3.9))
ax = fig.add_axes([0.295, 0.20, 0.475, 0.67])
off = 0.17
for k, (m, label, color, marker) in enumerate(MODELS):
    for i, c in enumerate(ORDER):
        o, lo, hi = (get(m, c, x) for x in ["odds_ratio", "ci_low", "ci_high"])
        y = i + (k - 0.5) * 2 * off
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.8, solid_capstyle="butt")
        ax.plot([lo, lo], [y - 0.06, y + 0.06], color=color, linewidth=1.2)
        ax.plot([hi, hi], [y - 0.06, y + 0.06], color=color, linewidth=1.2)
        ax.plot(o, y, marker=marker, markersize=6.5, color=color, markeredgecolor="white",
                markeredgewidth=0.8, linestyle="none", label=label if i == 0 else None)
        ax.text(1.02, y, f"{o:.2f} [{lo:.2f}, {hi:.2f}]", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=FS, color=INK)
ax.axvline(1, color="#555555", linewidth=0.9, linestyle="--")
ax.set_xscale("log")
ax.set_xlim(0.4, 5)
ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels(NAMES)
ax.invert_yaxis()
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Odds ratio of the split order (log scale)\n← favors joined          favors split →")
ax.xaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.text(1.02, -0.62, "OR [95% CI]", transform=ax.get_yaxis_transform(), ha="left", va="center",
        fontsize=FS, fontweight="bold", color=INK)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
          handletextpad=0.3, columnspacing=2.0)
save(fig, "fig_constraint_odds_ratios")

MIN_TOKENS = 5
EXAMPLES = {"carry out": (125, 4), "take out": (7, -3), "take off": (7, -3)}

pv = pd.read_csv(SRC / "04_combinations.csv")
pv = pv[pv.tokens >= MIN_TOKENS]
corr = pd.read_csv(SRC / "05_verb_correlation.csv")
rho = corr[corr.min_tokens_per_verb == MIN_TOKENS].iloc[0].spearman_rho
rho = f"{rho:.2f}".replace("0.", ".", 1)

fig, ax = plt.subplots(figsize=(5.2, 5.0))
ax.plot([0, 100], [0, 100], color="#555555", linewidth=0.9, linestyle="--", zorder=1)
ax.scatter(pv.human_split_pct, pv.pythia_mean_p_split_pct, s=22, color=BLUE, alpha=0.55,
           edgecolor="white", linewidth=0.4, zorder=2)
ex = pv[pv.VerbPart.isin(EXAMPLES)]
ax.scatter(ex.human_split_pct, ex.pythia_mean_p_split_pct, s=44, color=ORANGE,
           edgecolor="white", linewidth=0.8, zorder=3)
for _, r in ex.iterrows():
    ax.annotate(r.VerbPart, (r.human_split_pct, r.pythia_mean_p_split_pct), xytext=EXAMPLES[r.VerbPart],
                textcoords="offset points", fontsize=FS, style="italic", color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color="#555555", linewidth=0.6, shrinkA=2, shrinkB=4)
                if r.VerbPart == "carry out" else None)
ax.set_xlim(-2, 102)
ax.set_ylim(-2, 102)
ax.set_xticks(range(0, 101, 20))
ax.set_yticks(range(0, 101, 20))
ax.set_aspect("equal")
ax.set_xlabel("Split tokens in the human corpus data (%)")
ax.set_ylabel("Model's mean $p_{\\mathrm{split}}$ (%)")
ax.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
ax.text(0.03, 0.97, f"Spearman's ρ = {rho}\n{len(pv)} combinations", transform=ax.transAxes,
        ha="left", va="top", fontsize=FS, color=INK)
fig.tight_layout()
save(fig, "fig_verb_correlation")

print(f"Font: {FONT}. Saved fig_constraint_odds_ratios and fig_verb_correlation (png and pdf) in {OUT}")
