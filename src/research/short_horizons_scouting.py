"""Short horizons + scouting protocols + per-player SHAP for football2.

New file, separate from experiments.py, so the paper's e1-e14 results are
not overwritten. Usage on the laptop, from the football2 folder:
    python src/research/short_horizons_scouting.py

Runs, in order:
  1. e2_short  - e2 benchmark at horizons 30 / 60 / 120 days
                (same models as e2, same purged temporal split)
  2. e15       - three evaluation protocols at 365 days:
                A known-player temporal (the e2 split)
                B player-disjoint temporal (test players never in train)
                C newly observed players (first seen after the cutoff)
  3. e6b       - SHAP waterfalls for 2 named-by-data players:
                largest predicted rise and largest predicted fall
                in the e6 test sample (same sample, seed 1), with
                their names in the file names and a per-feature CSV.

Outputs (results/):
  e2_short_horizons.csv, e2_short_bootstrap.csv,
  e2_short_target_gaps.csv, e15_protocols.csv,
  e6b_shap_players.csv,
  e6b_shap_waterfall_<player>_rise.png,
  e6b_shap_waterfall_<player>_fall.png

Honest notes, built into the outputs:
  * build_dataset.py takes the valuation CLOSEST to D+horizon within
    +-120 days. For a 30-day horizon the actual target can be up to
    120 days away, so e2_short reports median target gap and the share
    of targets within 30 days of the intended horizon.
  * Transfermarkt values move in steps. At 30/60 days most values do
    not change at all, so the Naive (no change) baseline looks strong.
    Every row therefore reports pct_changed, and direction accuracy
    (in evaluate()) is already computed only on rows that changed.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RAW  # noqa: E402
from train import FEATURE_SETS, CAT, TARGET  # noqa: E402
from experiments import (  # noqa: E402
    OUT, SEED, load_split, estimators, make_pipe, evaluate, bootstrap,
    age_baseline_predict, _group_of,
)


def _pct_changed(test):
    y = test[TARGET].to_numpy(float)
    cur = test["current_value_eur"].to_numpy(float)
    moved = y != cur
    return float(moved.mean() * 100), int(moved.sum())


def _target_gap_stats(df, horizon_days):
    gap = (df["target_date"] - df["date"]).dt.days.to_numpy(float)
    intended = float(horizon_days)
    return {
        "median_target_gap_days": float(np.median(gap)),
        "mean_target_gap_days": float(np.mean(gap)),
        "pct_target_within_30d_of_horizon": float(
            np.mean(np.abs(gap - intended) <= 30) * 100),
        "pct_target_within_15d_of_horizon": float(
            np.mean(np.abs(gap - intended) <= 15) * 100),
    }


# ------------------------------------------------------------------ 1. e2_short
def e2_short(horizons=(30, 60, 120)):
    rows, boots, gaps = [], [], []
    for h in horizons:
        df, train, test, cutoff = load_split(h)
        print(f"\nhorizon {h}d: train {len(train):,} test {len(test):,}"
              f" cutoff {cutoff.date()}", flush=True)
        pct_chg, n_chg = _pct_changed(test)
        gap = _target_gap_stats(df, h)
        gaps.append({"horizon_days": h, "n_all": len(df),
                     "n_train": len(train), "n_test": len(test),
                     "cutoff": cutoff.date(), **gap,
                     "pct_changed_test": pct_chg, "n_changed_test": n_chg})
        print(f"  target gap median {gap['median_target_gap_days']:.0f}d,"
              f" within 30d of {h}d: {gap['pct_target_within_30d_of_horizon']:.1f}%"
              f" | test values changed: {pct_chg:.1f}% (n={n_chg:,})", flush=True)
        cur = test["current_value_eur"].values.astype(float)
        base = {"horizon_days": h, "protocol": "known-player temporal",
                "n_train": len(train), "n_test": len(test),
                "n_test_players": int(test["player_id"].nunique()),
                "mean_future_value": float(test[TARGET].mean()),
                "pct_changed": pct_chg, "n_changed": n_chg,
                "median_target_gap_days": gap["median_target_gap_days"]}
        rows.append({"features": "with_current_value", "model": "Naive (no change)",
                     **base, **evaluate(test[TARGET], cur, cur)})
        best = None
        for name, est in estimators().items():
            num = FEATURE_SETS["with_current_value"]
            pipe = make_pipe(est, num, CAT, True).fit(train[num + CAT], train[TARGET])
            pr = np.clip(pipe.predict(test[num + CAT]), 0, None)
            r = {"features": "with_current_value", "model": name,
                 **base, **evaluate(test[TARGET], pr, cur)}
            rows.append(r)
            print(f"  {name} MAE={r['MAE_eur']:,.0f} RMSLE={r['RMSLE']:.3f}"
                  f" dir={r['direction_acc_pct']:.1f}", flush=True)
            if best is None or r["RMSLE"] < best[0]:
                best = (r["RMSLE"], name, pr)
        num = FEATURE_SETS["stats_only"]
        pipe = make_pipe(estimators()["HistGradientBoosting"], num, CAT, False).fit(
            train[num + CAT], train[TARGET])
        pr = np.clip(pipe.predict(test[num + CAT]), 0, None)
        rows.append({"features": "stats_only", "model": "HistGradientBoosting",
                     **base, **evaluate(test[TARGET], pr, cur)})
        b = bootstrap(test[TARGET], cur, best[2])
        boots.append({"horizon_days": h, "best_model": best[1],
                      **{f"{k}_{s}": round(v[i], 4)
                         for k, v in b.items()
                         for i, s in enumerate(["mean", "lo95", "hi95"])}})
        print("  bootstrap", boots[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "e2_short_horizons.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "e2_short_bootstrap.csv", index=False)
    pd.DataFrame(gaps).round(4).to_csv(OUT / "e2_short_target_gaps.csv", index=False)
    print("e2_short done -> e2_short_horizons.csv, e2_short_bootstrap.csv,"
          " e2_short_target_gaps.csv", flush=True)


# ------------------------------------------------------------------ 2. e15 protocols
def _fit_predict(train, test, model_name, feature_set):
    num = FEATURE_SETS[feature_set]
    growth = feature_set == "with_current_value"
    pipe = make_pipe(estimators()[model_name], num, CAT, growth).fit(
        train[num + CAT], train[TARGET])
    return np.clip(pipe.predict(test[num + CAT]), 0, None)


def e15(horizon_days=365):
    df, train_known, test_known, cutoff = load_split(horizon_days)
    print(f"\ne15 protocols at {horizon_days}d, cutoff {cutoff.date()}", flush=True)

    # B: player-disjoint — 20% of players, chosen once with SEED, never in train
    rng = np.random.default_rng(SEED)
    players = df["player_id"].unique()
    test_players = set(rng.choice(players, size=int(round(len(players) * 0.20)),
                                  replace=False))
    train_disjoint = df[(df["target_date"] <= cutoff)
                        & (~df["player_id"].isin(test_players))].reset_index(drop=True)
    test_disjoint = df[(df["date"] > cutoff)
                       & (df["player_id"].isin(test_players))].reset_index(drop=True)

    # C: newly observed — first valuation/reference date after the cutoff
    first_seen = df.groupby("player_id")["date"].min()
    new_players = set(first_seen[first_seen > cutoff].index)
    test_new = df[(df["date"] > cutoff)
                  & (df["player_id"].isin(new_players))].reset_index(drop=True)
    print(f"  disjoint: train {len(train_disjoint):,} test {len(test_disjoint):,}"
          f" ({len(test_players):,} test players)", flush=True)
    print(f"  newly observed: test {len(test_new):,}"
          f" ({len(new_players):,} players first seen after cutoff)", flush=True)

    protocols = [
        ("A known-player temporal", train_known, test_known),
        ("B player-disjoint temporal", train_disjoint, test_disjoint),
        ("C newly observed players", train_known, test_new),
    ]
    rows = []
    for pname, train, test in protocols:
        if len(test) < 50:
            print(f"  {pname}: only {len(test)} test rows — reporting, flag small_n",
                  flush=True)
        cur = test["current_value_eur"].values.astype(float)
        pct_chg, n_chg = _pct_changed(test)
        base = {"protocol": pname, "horizon_days": horizon_days,
                "n_train": len(train), "n_test": len(test),
                "n_train_players": int(train["player_id"].nunique()),
                "n_test_players": int(test["player_id"].nunique()),
                "pct_changed": pct_chg, "n_changed": n_chg}
        # Naive + age baseline need no fitting
        for model, pr in [
                ("Naive (no change)", cur),
                ("Age-adjusted baseline",
                 np.clip(age_baseline_predict(train, test), 0, None))]:
            rows.append({"features": "with_current_value", "model": model,
                         **base, **evaluate(test[TARGET], pr, cur)})
        # Gradient boosting, with current value and stats-only (scouting)
        for model_name, feature_set in [
                ("HistGradientBoosting", "with_current_value"),
                ("CatBoost", "with_current_value"),
                ("HistGradientBoosting", "stats_only")]:
            pr = _fit_predict(train, test, model_name, feature_set)
            r = {"features": feature_set, "model": model_name,
                 **base, **evaluate(test[TARGET], pr, cur)}
            rows.append(r)
            print(f"  {pname} | {feature_set} {model_name}:"
                  f" n_test={len(test):,} MAE={r['MAE_eur']:,.0f}"
                  f" RMSLE={r['RMSLE']:.3f} dir={r['direction_acc_pct']:.1f}",
                  flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "e15_protocols.csv", index=False)
    print("e15 done -> e15_protocols.csv", flush=True)


# ------------------------------------------------------------------ 3. e6b per-player SHAP
def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_") or "player"


def e6b():
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df, train, test, cutoff = load_split(365)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["XGBoost"], num, CAT, True).fit(
        train[num + CAT], train[TARGET])
    inner = pipe.estimator_
    pre = inner.named_steps["pre"]
    mdl = inner.named_steps["model"]
    # Same 2,000-row test sample as e6 (seed 1), so rise/fall are the e6 pair.
    samp = test.sample(2000, random_state=1).reset_index(drop=True)
    Xt = pre.transform(samp[num + CAT])
    names = pre.get_feature_names_out()
    sv = shap.TreeExplainer(mdl).shap_values(Xt)
    groups = [_group_of(n, CAT) for n in names]
    G = pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T
    imp = G.abs().mean().sort_values(ascending=False)
    base_value = float(np.ravel(shap.TreeExplainer(mdl).expected_value)[0])
    pl = pd.read_csv(RAW / "players.csv.gz",
                     usecols=["player_id", "name"]).set_index("player_id")["name"]
    pred_total = G.sum(axis=1)
    detail_rows = []
    for tag, i in [("rise", int(pred_total.idxmax())),
                   ("fall", int(pred_total.idxmin()))]:
        feats = [c for c in imp.index[:10]]
        row = samp.loc[i]
        pid = int(row["player_id"])
        name = pl.get(pid, str(pid))
        cur = float(row["current_value_eur"])
        actual = float(row[TARGET])
        pred = float(np.clip(pipe.predict(samp.loc[[i], num + CAT]), 0, None)[0])
        e1_ = shap.Explanation(
            values=G.loc[i, feats].values, base_values=base_value,
            data=[str(row[f]) if f in samp.columns else "" for f in feats],
            feature_names=feats)
        plt.figure()
        shap.plots.waterfall(e1_, show=False)
        plt.gcf().set_size_inches(8, 4.5)
        plt.title(f"Local explanation ({tag}): {name}, age {row['age']:.0f},"
                  f" current {cur:,.0f} EUR, predicted {pred:,.0f} EUR,"
                  f" actual {actual:,.0f} EUR")
        plt.tight_layout()
        fname = f"e6b_shap_waterfall_{_safe_name(name)}_{tag}.png"
        plt.savefig(OUT / fname, dpi=170)
        plt.close("all")
        print(f"  e6b {tag}: {name} (id {pid}), age {row['age']:.0f},"
              f" current {cur:,.0f} -> predicted {pred:,.0f},"
              f" actual {actual:,.0f} -> {fname}", flush=True)
        for f in feats:
            detail_rows.append({
                "tag": tag, "player_id": pid, "name": name,
                "age": float(row["age"]),
                "current_value_eur": cur, "predicted_value_eur": pred,
                "actual_future_value_eur": actual,
                "feature": f, "shap_log_ratio": float(G.loc[i, f]),
                "feature_value": str(row[f]) if f in samp.columns else "",
            })
    pd.DataFrame(detail_rows).round(5).to_csv(OUT / "e6b_shap_players.csv",
                                              index=False)
    print("e6b done -> e6b_shap_players.csv + 2 waterfall PNGs", flush=True)


if __name__ == "__main__":
    print("short_horizons_scouting: e2_short (30/60/120) -> e15 -> e6b",
          flush=True)
    e2_short()
    e15()
    e6b()
    print("ALL DONE: e2_short_horizons.csv, e2_short_bootstrap.csv,"
          " e2_short_target_gaps.csv, e15_protocols.csv,"
          " e6b_shap_players.csv + e6b waterfall PNGs", flush=True)
