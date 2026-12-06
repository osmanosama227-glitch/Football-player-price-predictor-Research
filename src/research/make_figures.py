"""Publication figures (IEEE column widths: 3.5 in single, 7.16 in double). Output: results/figures/*.png|pdf"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "research"))
R, F = ROOT / "results", ROOT / "results" / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "figure.dpi": 150})
NAVY, GRAY, RED = "#1F3864", "#9a9a9a", "#b03a2e"


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(F / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def bars(ax, labels, mean, sd, hatched, ylim=(0, 1.05)):
    x = np.arange(len(labels))
    for i in range(len(x)):
        ax.bar(x[i], mean[i], yerr=sd[i], width=0.62, color=GRAY if hatched[i] else NAVY, hatch="///" if hatched[i] else None,
               edgecolor="white" if not hatched[i] else "black", linewidth=0.4, capsize=2, error_kw={"lw": 0.7})
        ax.text(x[i], mean[i] + (sd[i] if sd[i] == sd[i] else 0) + 0.015, f"{mean[i]:.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(*ylim); ax.set_ylabel("R$^2$ (mean $\\pm$ sd, 5 splits)")


# ---------------- Fig 1: audit
e8, e9 = pd.read_csv(R / "e8_fe005322.csv"), pd.read_csv(R / "e9_sofifa.csv")
e8 = e8[~e8.config.str.startswith("No model")]
e9 = e9[~e9.config.str.startswith("A2.")]   # A2 (all 52 columns incl. index/ID/name) is reported in the text, not plotted
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [4, 5]})
bars(axs[0], ["All 21\nfeatures", "$-$ highest\nvalue", "$-$ player,\nname IDs", "$-$ both"], e8.R2_mean.values, e8.R2_sd.values,
     [False, True, False, True])
axs[0].set_title("(a) FE005322 (random 80/20 splits)")
bars(axs[1], ["All 49\nfeatures", "$-$ Overall,\nPotential", "$-$ also Intl.\nreputation", "Overall +\nPotential +\nAge", "Overall\nonly"],
     e9.R2_mean.values, e9.R2_sd.values, [False, True, True, False, True])
axs[1].set_title("(b) SoFIFA 2019 (392/99 split)"); axs[1].set_ylabel("")
fig.tight_layout(w_pad=1.2); save(fig, "fig1_audit")

# ---------------- Fig 2: forecasting
h = pd.read_csv(R / "e2_horizons.csv"); y = pd.read_csv(R / "e5_rolling_by_year.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), gridspec_kw={"width_ratios": [3, 4]})
ax = axs[0]; hs = [182, 365, 730]; w = 0.26
naive = [h[(h.horizon_days == k) & (h.model == "Naive (no change)")].RMSLE.iloc[0] for k in hs]
best = [h[(h.horizon_days == k) & (h.features == "with_current_value") & (h.model != "Naive (no change)")].RMSLE.min() for k in hs]
stat = [h[(h.horizon_days == k) & (h.features == "stats_only")].RMSLE.iloc[0] for k in hs]
x = np.arange(3)
for off, vals, lab, col, hat in [(-w, naive, "No change", GRAY, "///"), (0, best, "Best model", NAVY, None), (w, stat, "Stats only", "white", "..")]:
    ax.bar(x + off, vals, w, label=lab, color=col, hatch=hat, edgecolor="black" if hat else "white", linewidth=0.5)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(["6 months", "12 months", "24 months"]); ax.set_ylabel("RMSLE (lower is better)")
ax.set_ylim(0, 1.2); ax.legend(frameon=False, loc="upper center", ncol=3, columnspacing=0.9, handlelength=1.4, fontsize=6.3); ax.set_title("(a) Forecast horizon")
ax = axs[1]
sty = {"Naive (no change)": ("k", "--", "o", "No change"), "Ridge": ("#6a8fc4", "-", "s", "Ridge"),
       "HistGradientBoosting": (NAVY, "-", "^", "HistGB"), "CatBoost": (RED, "-", "D", "CatBoost"),
       "HGB stats-only": (GRAY, ":", "v", "Stats only")}
for m, (c, ls, mk, lab) in sty.items():
    d = y[y.model == m].sort_values("test_year"); ax.plot(d.test_year, d.RMSLE, color=c, ls=ls, marker=mk, ms=3.2, lw=1, label=lab)
ax.set_xlabel("Test year (training uses earlier labels only)"); ax.set_ylabel("RMSLE"); ax.set_ylim(0.35, 1.13)
ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=6.2, columnspacing=0.8, handlelength=1.8); ax.set_title("(b) Rolling-origin evaluation, 12 months")
fig.tight_layout(w_pad=1.2); save(fig, "fig2_forecast")

# ---------------- Fig 3: ablation
a = pd.read_csv(R / "e4_ablation.csv")
a = a[~a.config.isin(["Full model", "Naive (no change)", "No value information (stats only)"])].copy()
order = ["- career totals", "- league", "- profile (height, position, foot)", "- performance stats", "- value history (keep current value)",
         "- age", "Current value + age only", "Current value only"]
a = a.set_index("config").loc[order].reset_index()
lab = ["Remove career totals", "Remove league", "Remove profile (height,\nposition, foot)", "Remove performance\nstatistics", "Remove value history\n(keep current value)",
       "Remove age", "Only current value + age", "Only current value"]
fig, ax = plt.subplots(figsize=(3.5, 3.1))
yy = np.arange(len(a))[::-1]
err = np.array([a.dRMSLE_vs_full - a.dRMSLE_lo95, a.dRMSLE_hi95 - a.dRMSLE_vs_full]).clip(min=0)
keep_only = np.array([c.startswith("Current value") for c in a.config])
for yi, v, e, ko in zip(yy, a.dRMSLE_vs_full, err.T, keep_only):
    ax.barh(yi, v, xerr=e.reshape(2, 1), color=GRAY if ko else NAVY, hatch="///" if ko else None, edgecolor="black" if ko else "white",
            linewidth=0.4, error_kw={"lw": 0.7, "capsize": 1.8}, height=0.62)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=NAVY, label="One feature group removed"), Patch(facecolor=GRAY, hatch="///", edgecolor="black", label="Only these features kept")],
          frameon=False, fontsize=6.3, loc="center right", bbox_to_anchor=(0.79, 0.62))
nv = float(pd.read_csv(R / "e4_ablation.csv").query("config == 'Naive (no change)'").dRMSLE_vs_full.iloc[0])
ax.axvline(nv, color="k", ls="--", lw=0.8); ax.text(nv - 0.003, len(a) - 0.45, "No change\n(+0.102)", ha="right", va="top", fontsize=6.3)
ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=6.6); ax.set_xlabel("Increase in RMSLE vs. full model (95% CI)")
ax.set_xlim(-0.003, 0.125); fig.tight_layout(); save(fig, "fig3_ablation")

# ---------------- Fig 4: SHAP (recompute)
import shap
import experiments as ex
df, train, test, cutoff = ex.load_split(365)
num = ex.FEATURE_SETS["with_current_value"]
pipe = ex.make_pipe(ex.estimators()["XGBoost"], num, ex.CAT, True).fit(train[num + ex.CAT], train[ex.TARGET])
inner = pipe.estimator_; pre, mdl = inner.named_steps["pre"], inner.named_steps["model"]
samp = test.sample(2000, random_state=1).reset_index(drop=True)
sv = shap.TreeExplainer(mdl).shap_values(pre.transform(samp[num + ex.CAT]))
G = pd.DataFrame(sv, columns=[ex._group_of(n, ex.CAT) for n in pre.get_feature_names_out()]).T.groupby(level=0).sum().T
imp = G.abs().mean().sort_values(ascending=False); share = 100 * imp / imp.sum()
nice = {"age": "Age", "value_trend": "Value trend", "log_prev_value": "Previous value", "league": "League", "log_current_value": "Current value",
        "days_since_prev": "Days since prev. value", "minutes": "Minutes played", "log_prev2_value": "2nd previous value"}
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1.25, 1, 1]})
top = share.head(8)[::-1]
axs[0].barh([nice.get(k, k) for k in top.index], top.values, color=NAVY, height=0.65)
for i, v in enumerate(top.values): axs[0].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=6.3)
axs[0].set_xlabel("Share of mean |SHAP| (%)"); axs[0].set_xlim(0, 38); axs[0].set_title("(a) Global importance")
for ax, c, t, xl in [(axs[1], "age", "(b) Age", "Age (years)"), (axs[2], "value_trend", "(c) Value trend", "Log change, previous to current value")]:
    ax.scatter(samp[c], G[c], s=2.5, alpha=0.35, color=NAVY, lw=0)
    bins = pd.qcut(samp[c].rank(method="first"), 20, labels=False); m = pd.DataFrame({"x": samp[c], "y": G[c], "b": bins}).groupby("b").median()
    ax.plot(m.x, m.y, color=RED, lw=1.3); ax.axhline(0, color="gray", lw=0.6); ax.set_xlabel(xl, fontsize=7); ax.set_title(t)
axs[1].set_ylabel("SHAP (log growth)"); axs[2].set_xlim(-1.3, 2.5)
fig.tight_layout(w_pad=0.9); save(fig, "fig4_shap")
share.round(3).to_csv(R / "figures" / "fig4_shap_shares.csv")
print("figures done", sorted(p.name for p in F.glob("*.png")))
