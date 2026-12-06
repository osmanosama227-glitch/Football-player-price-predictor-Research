"""Single-column (3.5 in) versions of Figs. 1, 2 and 4 as used in the IEEE two-column paper.
Fig. 3 is already single-column (see make_figures.py).  Output: results/figures/ieee/*.png
Needs the results of e2, e5, e8, e9 (and re-computes the SHAP values for Fig. 4, about 2 minutes)."""
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "research"))
R = ROOT / "results"; F = R / "figures" / "ieee"; F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"], "font.size": 7,
                     "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5, "figure.dpi": 150})
NAVY, GRAY, RED = "#1F3864", "#9a9a9a", "#b03a2e"
W = 3.5


def save(fig, name):
    fig.savefig(F / f"{name}.png", dpi=400, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


def bars(ax, labels, mean, sd, hatched, lab_fs=5.6):
    x = np.arange(len(labels))
    for i in range(len(x)):
        ax.bar(x[i], mean[i], yerr=sd[i], width=0.62, color=GRAY if hatched[i] else NAVY, hatch="///" if hatched[i] else None,
               edgecolor="black" if hatched[i] else "white", linewidth=0.4, capsize=1.6, error_kw={"lw": 0.6})
        ax.text(x[i], mean[i] + sd[i] + 0.02, f"{mean[i]:.3f}", ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=lab_fs); ax.set_ylim(0, 1.12); ax.set_ylabel("R$^2$ (mean $\\pm$ sd)")


# ---- Fig. 1: audit (FE005322 and SoFIFA)
e8, e9 = pd.read_csv(R / "e8_fe005322.csv"), pd.read_csv(R / "e9_sofifa.csv")
e8 = e8[~e8.config.str.startswith("No model")]
e9 = e9[~e9.config.str.startswith("A2.")]
fig, axs = plt.subplots(2, 1, figsize=(W, 3.9))
bars(axs[0], ["All 21\nfeatures", "$-$ highest\nvalue", "$-$ player,\nname IDs", "$-$ both"], e8.R2_mean.values, e8.R2_sd.values, [False, True, False, True], 6)
axs[0].set_title("(a) FE005322 (random 80/20 splits)")
bars(axs[1], ["All 49\nfeatures", "$-$ Overall,\nPotential", "$-$ also\nIntl. rep.", "Overall +\nPotential\n+ Age", "Overall\nonly"], e9.R2_mean.values, e9.R2_sd.values, [False, True, True, False, True])
axs[1].set_title("(b) SoFIFA 2019 (392/99 split)")
fig.tight_layout(h_pad=1.0); save(fig, "fig1_audit")

# ---- Fig. 2: horizons and rolling-origin
h = pd.read_csv(R / "e2_horizons.csv"); y = pd.read_csv(R / "e5_rolling_by_year.csv")
fig, axs = plt.subplots(2, 1, figsize=(W, 4.1))
ax = axs[0]; hs = [182, 365, 730]; w = 0.26; x = np.arange(3)
naive = [h[(h.horizon_days == k) & (h.model == "Naive (no change)")].RMSLE.iloc[0] for k in hs]
best = [h[(h.horizon_days == k) & (h.features == "with_current_value") & (h.model != "Naive (no change)")].RMSLE.min() for k in hs]
stat = [h[(h.horizon_days == k) & (h.features == "stats_only")].RMSLE.iloc[0] for k in hs]
for off, vals, lab, col, hat in [(-w, naive, "No change", GRAY, "///"), (0, best, "Best model", NAVY, None), (w, stat, "Stats only", "white", "..")]:
    ax.bar(x + off, vals, w, label=lab, color=col, hatch=hat, edgecolor="black" if hat else "white", linewidth=0.4)
    for xi, v in zip(x + off, vals): ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.4)
ax.set_xticks(x); ax.set_xticklabels(["6 months", "12 months", "24 months"]); ax.set_ylabel("RMSLE")
ax.set_ylim(0, 1.25); ax.legend(frameon=False, loc="upper center", ncol=3, columnspacing=0.9, handlelength=1.3); ax.set_title("(a) Forecast horizon")
ax = axs[1]
sty = {"Naive (no change)": ("k", "--", "o", "No change"), "Ridge": ("#6a8fc4", "-", "s", "Ridge"), "HistGradientBoosting": (NAVY, "-", "^", "HistGB"),
       "CatBoost": (RED, "-", "D", "CatBoost"), "HGB stats-only": (GRAY, ":", "v", "Stats only")}
for m, (c, ls, mk, lab) in sty.items():
    d = y[y.model == m].sort_values("test_year"); ax.plot(d.test_year, d.RMSLE, color=c, ls=ls, marker=mk, ms=2.6, lw=0.9, label=lab)
ax.set_xlabel("Test year"); ax.set_ylabel("RMSLE"); ax.set_ylim(0.35, 1.18)
ax.legend(frameon=False, ncol=5, loc="upper center", fontsize=5.4, columnspacing=0.6, handlelength=1.5, handletextpad=0.3); ax.set_title("(b) Rolling-origin evaluation, 12 months")
fig.tight_layout(h_pad=1.0); save(fig, "fig2_forecast")

# ---- Fig. 4: SHAP (values are cached in the system temp folder after the first run)
import tempfile
cache = Path(tempfile.gettempdir()) / "shap_cache_fig4.pkl"
if cache.exists():
    G, samp = pickle.load(open(cache, "rb"))
else:
    import shap, experiments as ex
    df, train, test, cutoff = ex.load_split(365)
    num = ex.FEATURE_SETS["with_current_value"]
    pipe = ex.make_pipe(ex.estimators()["XGBoost"], num, ex.CAT, True).fit(train[num + ex.CAT], train[ex.TARGET])
    inner = pipe.estimator_; pre, mdl = inner.named_steps["pre"], inner.named_steps["model"]
    samp = test.sample(2000, random_state=1).reset_index(drop=True)
    sv = shap.TreeExplainer(mdl).shap_values(pre.transform(samp[num + ex.CAT]))
    G = pd.DataFrame(sv, columns=[ex._group_of(n, ex.CAT) for n in pre.get_feature_names_out()]).T.groupby(level=0).sum().T
    samp = samp[["age", "value_trend"]]
    pickle.dump((G, samp), open(cache, "wb"))
imp = G.abs().mean().sort_values(ascending=False); share = 100 * imp / imp.sum()
nice = {"age": "Age", "value_trend": "Value trend", "log_prev_value": "Previous value", "league": "League", "log_current_value": "Current value",
        "days_since_prev": "Days since prev. value", "minutes": "Minutes played", "log_prev2_value": "2nd previous value"}
fig = plt.figure(figsize=(W, 3.9)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.62, wspace=0.42)
a0 = fig.add_subplot(gs[0, :]); top = share.head(8)[::-1]
a0.barh([nice.get(k, k) for k in top.index], top.values, color=NAVY, height=0.65)
for i, v in enumerate(top.values): a0.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=5.6)
a0.set_xlabel("Share of mean |SHAP| (%)"); a0.set_xlim(0, 38); a0.set_title("(a) Global importance")
for k, (c, t, xl) in enumerate([("age", "(b) Age", "Age (years)"), ("value_trend", "(c) Value trend", "Log change in value")]):
    ax = fig.add_subplot(gs[1, k]); ax.scatter(samp[c], G[c], s=1.6, alpha=0.35, color=NAVY, lw=0)
    bins = pd.qcut(samp[c].rank(method="first"), 20, labels=False); m = pd.DataFrame({"x": samp[c], "y": G[c], "b": bins}).groupby("b").median()
    ax.plot(m.x, m.y, color=RED, lw=1.1); ax.axhline(0, color="gray", lw=0.5); ax.set_xlabel(xl); ax.set_title(t)
    if k == 0: ax.set_ylabel("SHAP (log growth)")
    else: ax.set_xlim(-1.3, 2.5)
save(fig, "fig4_shap")
print("ieee figures done")
