"""SHAP comparison figure for two (or more) named players, side by side (12-month XGBoost growth model).

Usage:  python src/research/shap_compare_players.py --players "Lamine Yamal" "Luka Modric"
        python src/research/shap_compare_players.py --players "Bukayo Saka" "Erling Haaland" --date 2024-12
Outputs: results/shap_compare_<a>_<b>.png / .pdf and .csv (SHAP in log(future/current value) units).
For each player the latest reference row with a known 12-month outcome is used (or the row closest to --date).
"""
import argparse, re, sys, unicodedata
from pathlib import Path
import numpy as np, pandas as pd
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW, PROCESSED  # noqa: E402
from train import FEATURE_SETS, CAT, TARGET  # noqa: E402
from experiments import OUT, load_split, estimators, make_pipe, _group_of  # noqa: E402

def norm(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--date", default=None, help="YYYY or YYYY-MM: use the row closest to this date")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--stack", action="store_true", help="stack the panels vertically (single-column figure for a two-column paper)")
    a = ap.parse_args()
    import shap, matplotlib
    matplotlib.use("Agg"); import matplotlib.pyplot as plt
    df, train, _, _ = load_split(365)
    names = pd.read_csv(RAW / "players.csv.gz", usecols=["player_id", "name"])
    df = df.merge(names, on="player_id", how="left"); df["_n"] = df["name"].map(norm)
    rows = []
    for q in a.players:
        r = df[df["_n"] == norm(q)]
        if r.empty: r = df[df["_n"].str.contains(norm(q), regex=False, na=False)]
        if r.empty: sys.exit(f"no player matching {q}")
        if r["player_id"].nunique() > 1: sys.exit(f"{q}: several players match, use the full name")
        r = r.sort_values("date")
        if a.date:
            t = pd.Timestamp(a.date + ("-01" if len(a.date) == 4 else "") + ("-01" if len(a.date) == 4 else ""))
            r = r.iloc[[int((r["date"] - t).abs().argmin())]]
        rows.append(r.tail(1))
    sel = pd.concat(rows, ignore_index=True)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["XGBoost"], num, CAT, True).fit(train[num + CAT], train[TARGET])
    inner = pipe.estimator_; pre = inner.named_steps["pre"]; mdl = inner.named_steps["model"]
    expl = shap.TreeExplainer(mdl)
    sv = expl.shap_values(pre.transform(sel[num + CAT]))
    G = pd.DataFrame(sv, columns=[_group_of(n, CAT) for n in pre.get_feature_names_out()]).T.groupby(level=0).sum().T
    base = float(np.ravel(expl.expected_value)[0])
    pred = np.clip(pipe.predict(sel[num + CAT]), 0, None)
    n = len(sel)
    fs = 6.5 if a.stack else 8
    fig, axes = (plt.subplots(n, 1, figsize=(4.0, 2.0 * n), sharex=True) if a.stack else
                 plt.subplots(1, n, figsize=(5.6 * n, 4.6), sharex=True))
    axes = np.atleast_1d(axes); out = []
    xl = 0
    for i, ax in enumerate(axes):
        r = sel.iloc[i]; g = G.iloc[i]; top = g.abs().sort_values(ascending=False).index[:a.top]
        rest = g.drop(top).sum(); vals = list(g[top].values) + [rest]
        labs = [f"{f} = {r[f]:.3g}" if f in sel.columns and np.issubdtype(type(r[f]), np.number) else
                f"{f} = {r[f]}" if f in sel.columns else f for f in top] + [f"other ({len(g) - len(top)} features)"]
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, color=["#c0392b" if v > 0 else "#2e6fb7" for v in vals])
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=fs); ax.axvline(0, color="k", lw=.6); ax.tick_params(axis="x", labelsize=fs)
        for yy, v in zip(y, vals): ax.text(v + (0.01 if v >= 0 else -0.01), yy, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=fs - 1)
        ax.set_title(f"{r['name']} (age {r['age']:.0f}, {r['date'].date()})\ncurrent €{r['current_value_eur']/1e6:.1f}M → predicted €{pred[i]/1e6:.1f}M | actual €{r[TARGET]/1e6:.1f}M", fontsize=fs + 1)
        ax.set_xlabel("SHAP, log(future / current value)", fontsize=fs); xl = max(xl, max(abs(np.array(vals))) * 1.4)
        for f, v in zip(list(top) + ["other"], vals):
            out.append({"name": r["name"], "player_id": int(r["player_id"]), "date": str(r["date"].date()), "age": float(r["age"]),
                        "current_value_eur": float(r["current_value_eur"]), "predicted_value_eur": float(pred[i]),
                        "actual_future_value_eur": float(r[TARGET]), "feature": f, "shap_log_ratio": float(v),
                        "feature_value": str(r[f]) if f in sel.columns else ""})
    for ax in axes: ax.set_xlim(-xl, xl)
    if a.stack:
        fig.text(0.5, 0.004, f"Expected log growth {base:+.2f}. Red raises the forecast, blue lowers it.", ha="center", fontsize=fs - 0.5)
    else:
      fig.text(0.5, 0.005, f"Expected log growth over the training set: {base:+.2f}. Red raises the forecast, blue lowers it.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    tag = ("stacked_" if a.stack else "") + "_".join(re.sub(r"[^A-Za-z0-9]+", "", norm(p))[:12] for p in a.players)
    fig.savefig(OUT / f"shap_compare_{tag}.png", dpi=300); fig.savefig(OUT / f"shap_compare_{tag}.pdf")
    pd.DataFrame(out).round(5).to_csv(OUT / f"shap_compare_{tag}.csv", index=False)
    print(sel[["name", "date", "age", "current_value_eur", TARGET]].assign(pred=pred.round(0)).to_string(index=False))
    print(f"saved results/shap_compare_{tag}.png/.pdf/.csv")

if __name__ == "__main__":
    main()
