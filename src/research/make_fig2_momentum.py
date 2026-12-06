"""Fig. 2 with the age-adjusted and age + damped momentum baselines added (needs e2, e5, e17). Output: results/figures/ieee/fig2_forecast_v2.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / "results"; F = R / "figures" / "ieee"; F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
                     "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.5, "figure.dpi": 150})
NAVY, GRAY, RED, GREEN = "#1F3864", "#9a9a9a", "#b03a2e", "#2e7d4f"
h = pd.read_csv(R / "e2_horizons.csv"); y = pd.read_csv(R / "e5_rolling_by_year.csv")
mh = pd.read_csv(R / "e17_momentum_horizons.csv"); my = pd.read_csv(R / "e17_momentum_rolling.csv")
fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.1))
ax = axs[0]; hs = [182, 365, 730]; w = 0.16; x = np.arange(3)
g = lambda m, k: mh[(mh.horizon_days == k) & (mh.model == m)].RMSLE.iloc[0]
series = [("No change", [g("Naive (no change)", k) for k in hs], GRAY, "///"),
          ("Age", [g("Age-adjusted baseline", k) for k in hs], "#d9a441", "\\\\\\"),
          ("Age+mom.", [g("Age + damped momentum", k) for k in hs], GREEN, "xx"),
          ("Best model", [h[(h.horizon_days == k) & (h.features == "with_current_value") & (h.model != "Naive (no change)")].RMSLE.min() for k in hs], NAVY, None),
          ("Stats only", [h[(h.horizon_days == k) & (h.features == "stats_only")].RMSLE.iloc[0] for k in hs], "white", "..")]
for j, (lab, vals, col, hat) in enumerate(series):
    off = (j - 2) * w
    ax.bar(x + off, vals, w, label=lab, color=col, hatch=hat, edgecolor="black" if hat else "white", linewidth=0.4)
    for xi, v in zip(x + off, vals): ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=4.6)
ax.set_xticks(x); ax.set_xticklabels(["6 months", "12 months", "24 months"]); ax.set_ylabel("RMSLE")
ax.set_ylim(0, 1.3); ax.legend(frameon=False, loc="upper center", ncol=5, columnspacing=0.6, handlelength=1.2, handletextpad=0.3, fontsize=5.4); ax.set_title("(a) Forecast horizon")
ax = axs[1]
sty = {"Naive (no change)": (y, "k", "--", "o", "No change"), "Age-adjusted baseline": (my, "#d9a441", "-", "P", "Age"),
       "Age + damped momentum": (my, GREEN, "-", "X", "Age+mom."), "Ridge": (y, "#6a8fc4", "-", "s", "Ridge"), "HistGradientBoosting": (y, NAVY, "-", "^", "HistGB"),
       "CatBoost": (y, RED, "-", "D", "CatBoost"), "HGB stats-only": (y, GRAY, ":", "v", "Stats only")}
for m, (src, c, ls, mk, lab) in sty.items():
    d = src[src.model == m].sort_values("test_year"); ax.plot(d.test_year, d.RMSLE, color=c, ls=ls, marker=mk, ms=2.6, lw=0.9, label=lab)
ax.set_xlabel("Test year"); ax.set_ylabel("RMSLE"); ax.set_ylim(0.38, 1.22)
ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=5.2, columnspacing=0.5, handlelength=1.3, handletextpad=0.3); ax.set_title("(b) Rolling-origin evaluation, 12 months")
fig.tight_layout(h_pad=1.0); fig.savefig(F / "fig2_forecast_v2.png", dpi=400, bbox_inches="tight", pad_inches=0.02)
