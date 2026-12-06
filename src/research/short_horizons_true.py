"""e22 - TRUE short-horizon (30 / 60 / 120 day) forecasting benchmark.

Why this file exists
--------------------
e2_short (short_horizons_scouting.py) re-used the one-valuation-per-player-per-year dataset, so at 30 days the
"future" value was the reference valuation itself for 100% of samples. Here every valuation of every player is a
reference date D, and the target is defined so that the ACTUAL horizon is known and reported in days.

Two target definitions (both written to the same csv, column `target_def`):
  in_force : the valuation in force at D + h  (last valuation issued on or before D + h). The actual horizon is
             exactly h days by construction. Players with no valuation on/after D + h are dropped (not tracked any
             more), so retired / lost players are not counted as "unchanged". pct_changed is the share of samples
             whose value was re-issued inside (D, D + h].
  fresh    : a NEW valuation issued within +-tol days of D + h (tol = 10 / 15 / 30 for h = 30 / 60 / 120). The actual
             gap is measured (median, share inside tolerance). This is the "revaluation" task; it is biased towards
             players whose value was revised, so it is a robustness check, not the headline.

Evaluation protocols at every horizon (same as e15): A known-player temporal, B player-disjoint, C newly observed.
Extra group: "famous" = current value >= EUR 20M (protocol A only). Split: purged chronological, cutoff = latest
reference date - 365 days, train on samples whose target date <= cutoff, test on reference dates > cutoff.

Usage (from the repo root, 1 CPU core):
    python src/research/short_horizons_true.py build          # features at every valuation  (~3 min)
    python src/research/short_horizons_true.py run 30 in_force
    python src/research/short_horizons_true.py run 60 in_force
    python src/research/short_horizons_true.py run 120 in_force
    python src/research/short_horizons_true.py run 30 fresh   # and 60, 120
    python src/research/short_horizons_true.py merge          # -> results/e22_true_short_horizons.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")   # direction accuracy is NaN when no value changed (30 days)

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PROCESSED  # noqa: E402
from build_dataset import _read, window_features, add_prev, CUM  # noqa: E402
from train import FEATURE_SETS, CAT, TARGET  # noqa: E402
from experiments import OUT, SEED, make_pipe, evaluate, age_baseline_predict, estimators  # noqa: E402

REFS = PROCESSED / "refs_all_valuations.pkl"
VALS = PROCESSED / "val_all_slim.pkl"
TOL = {30: 10, 60: 15, 120: 30}
FAMOUS_EUR = 20_000_000


# --------------------------------------------------------------------------- build
def build(min_minutes=180):
    players = _read("players", usecols=["player_id", "name", "position", "sub_position", "date_of_birth",
                                        "height_in_cm", "foot"])
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    val_all = _read("player_valuations", usecols=["player_id", "date", "market_value_in_eur",
                                                  "player_club_domestic_competition_id"])
    val_all["date"] = pd.to_datetime(val_all["date"]).astype("datetime64[ns]")
    val_all = val_all.dropna(subset=["market_value_in_eur"])
    val_all = val_all[val_all["market_value_in_eur"] > 0]
    val_all = val_all.sort_values(["player_id", "date"]).reset_index(drop=True)
    g = val_all.groupby("player_id")
    val_all["prev_value"] = g["market_value_in_eur"].shift(1)
    val_all["prev_date"] = g["date"].shift(1)

    app = _read("appearances", usecols=["player_id", "date", "goals", "assists", "minutes_played"])
    app["date"] = pd.to_datetime(app["date"]).astype("datetime64[ns]")
    daily = (app.groupby(["player_id", "date"], as_index=False)
                .agg(goals=("goals", "sum"), assists=("assists", "sum"),
                     minutes=("minutes_played", "sum"), apps=("date", "size"))
                .sort_values(["player_id", "date"]))
    del app
    for c in ["goals", "assists", "minutes", "apps"]:
        daily["cum_" + c] = daily.groupby("player_id")[c].cumsum()
    cum = daily[["player_id", "date"] + CUM].rename(columns={"date": "cum_date"})

    # every valuation is a reference date (appearance data start July 2012, so earlier windows are incomplete)
    val = val_all[val_all["date"] >= "2013-07-01"].drop(columns=["prev_value", "prev_date"]).reset_index(drop=True)
    val["row"] = val.index
    val["end_date"] = val["date"]
    print(f"reference valuations: {len(val):,}", flush=True)
    wf = window_features(val[["row", "player_id", "end_date"]], cum)
    df = val.set_index("row").join(wf).reset_index(drop=True)
    df = add_prev(df, "date", val_all.assign(prev_value=val_all["prev_value"])).merge(players, on="player_id", how="left")
    df = df.rename(columns={"market_value_in_eur": "current_value_eur"})
    df["age"] = (df["date"] - df["date_of_birth"]).dt.days / 365.25
    df = df[(df["age"].between(15, 45)) & (df["minutes"] >= min_minutes)].copy()
    df["goals_per90"] = df["goals"] / df["minutes"] * 90
    df["assists_per90"] = df["assists"] / df["minutes"] * 90
    df["log_current_value"] = np.log1p(df["current_value_eur"])
    df["value_trend"] = df["log_current_value"] - df["log_prev_value"]
    df["league"] = df["player_club_domestic_competition_id"].fillna("unknown")
    for c in ["position", "sub_position", "foot"]:
        df[c] = df[c].fillna("unknown")
    keep = ["player_id", "name", "date", "age", "position", "sub_position", "league", "foot", "height_in_cm",
            "goals", "assists", "minutes", "apps", "goals_per90", "assists_per90", "career_goals",
            "career_minutes", "career_apps", "minutes_prev", "goals_prev", "current_value_eur",
            "log_current_value", "log_prev_value", "log_prev2_value", "days_since_prev", "value_trend"]
    df[keep].reset_index(drop=True).to_pickle(REFS)
    val_all[["player_id", "date", "market_value_in_eur"]].to_pickle(VALS)
    print(f"saved {len(df):,} reference rows ({df['player_id'].nunique():,} players) -> {REFS.name}", flush=True)


# --------------------------------------------------------------------------- targets
def make_targets(h, target_def):
    refs = pd.read_pickle(REFS)
    vals = pd.read_pickle(VALS)
    r = refs.copy()
    r["_i"] = np.arange(len(r))
    r["key"] = r["date"] + pd.Timedelta(days=h)
    right = (vals.rename(columns={"date": "target_issue_date", "market_value_in_eur": TARGET})
                 .sort_values("target_issue_date"))
    if target_def == "in_force":
        m = pd.merge_asof(r.sort_values("key"), right, left_on="key", right_on="target_issue_date",
                          by="player_id", direction="backward")
        last = vals.groupby("player_id")["date"].max()
        m = m[m[TARGET].notna() & (m["player_id"].map(last) >= m["key"])].copy()
        m["target_date"] = m["key"]
        m["actual_gap_days"] = float(h)
        m["reissued"] = (m["target_issue_date"] > m["date"]).astype(int)
    else:
        tol = TOL[h]
        m = pd.merge_asof(r.sort_values("key"), right, left_on="key", right_on="target_issue_date",
                          by="player_id", direction="nearest", tolerance=pd.Timedelta(days=tol))
        m = m[m[TARGET].notna()].copy()
        m["target_date"] = m["target_issue_date"]
        m["actual_gap_days"] = (m["target_date"] - m["date"]).dt.days.astype(float)
        m["reissued"] = 1
    return m.sort_values(["date", "player_id"]).reset_index(drop=True)


def split_protocols(df):
    cutoff = df["date"].max() - pd.Timedelta(days=365)
    train = df[df["target_date"] <= cutoff].reset_index(drop=True)
    test = df[df["date"] > cutoff].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    pl = np.sort(df["player_id"].unique())
    test_players = set(rng.choice(pl, size=int(round(len(pl) * 0.20)), replace=False))
    train_b = train[~train["player_id"].isin(test_players)].reset_index(drop=True)
    test_b = test[test["player_id"].isin(test_players)].reset_index(drop=True)
    first_seen = df.groupby("player_id")["date"].min()
    new_players = set(first_seen[first_seen > cutoff].index)
    test_c = test[test["player_id"].isin(new_players)].reset_index(drop=True)
    famous = test[test["current_value_eur"] >= FAMOUS_EUR].reset_index(drop=True)
    return cutoff, [("A known-player temporal", train, test), ("B player-disjoint temporal", train_b, test_b),
                    ("C newly observed players", train, test_c),
                    ("A, famous (value >= 20M EUR)", train, famous)]


# --------------------------------------------------------------------------- evaluation
def cluster_boot(test, preds, n=500, seed=0):
    """Player-level paired bootstrap of RMSLE(model) - RMSLE(reference). preds: dict name -> prediction array."""
    y = np.log1p(test[TARGET].to_numpy(float))
    se = {k: (y - np.log1p(np.clip(v, 0, None))) ** 2 for k, v in preds.items()}
    codes, uniq = pd.factorize(test["player_id"])
    P = len(uniq)
    cnt = np.bincount(codes, minlength=P).astype(float)
    S = {k: np.bincount(codes, weights=v, minlength=P) for k, v in se.items()}
    rng = np.random.default_rng(seed)
    w = rng.multinomial(P, np.ones(P) / P, size=n).astype(float)
    N = w @ cnt
    rm = {k: np.sqrt((w @ S[k]) / N) for k in S}
    out = {}
    for ref in ("naive", "age"):
        d = rm["hgb"] - rm[ref]
        out[f"d_RMSLE_vs_{ref}"] = float(np.mean(d))
        out[f"d_RMSLE_vs_{ref}_lo95"] = float(np.percentile(d, 2.5))
        out[f"d_RMSLE_vs_{ref}_hi95"] = float(np.percentile(d, 97.5))
    return out


def fit_predict(train, test, feature_set, name="HistGradientBoosting"):
    num = FEATURE_SETS[feature_set]
    pipe = make_pipe(estimators()[name], num, CAT, feature_set == "with_current_value").fit(
        train[num + CAT], train[TARGET])
    return np.clip(pipe.predict(test[num + CAT]), 0, None)


def run(h, target_def):
    t0 = time.time()
    df = make_targets(h, target_def)
    cutoff, protos = split_protocols(df)
    print(f"h={h} {target_def}: {len(df):,} samples ({df['player_id'].nunique():,} players), cutoff {cutoff.date()}"
          f", {time.time() - t0:.0f}s", flush=True)
    gap = df["actual_gap_days"]
    rows = []
    protos = protos if target_def == "in_force" else protos[:1] + protos[3:]
    models_cache = {}
    for pname, train, test in protos:
        if len(test) < 30:
            print(f"  {pname}: n_test={len(test)} < 30, skipped", flush=True)
            continue
        cur = test["current_value_eur"].to_numpy(float)
        moved = test[TARGET].to_numpy(float) != cur
        base = {"horizon_days": h, "target_def": target_def, "protocol": pname, "n_train": len(train),
                "n_test": len(test), "n_test_players": int(test["player_id"].nunique()),
                "pct_changed": float(moved.mean() * 100), "n_changed": int(moved.sum()),
                "actual_gap_median_days": float(test["actual_gap_days"].median()),
                "actual_gap_p10_days": float(test["actual_gap_days"].quantile(0.10)),
                "actual_gap_p90_days": float(test["actual_gap_days"].quantile(0.90))}
        # model key: train set is identical for A / C / famous, so fit once per distinct training set
        key = (pname.startswith("B"),)
        if key not in models_cache:
            models_cache[key] = None
        preds = {"naive": cur, "age": np.clip(age_baseline_predict(train, test), 0, None)}
        preds["hgb"] = fit_predict(train, test, "with_current_value")
        preds["stats"] = fit_predict(train, test, "stats_only")
        if target_def == "in_force" and pname.startswith("A known"):
            preds["catboost"] = fit_predict(train, test, "with_current_value", "CatBoost")
        boot = cluster_boot(test, {k: preds[k] for k in ("naive", "age", "hgb")}) if len(test) >= 100 else {}
        labels = {"naive": ("Naive (no change)", "with_current_value"), "age": ("Age-adjusted baseline", "with_current_value"),
                  "hgb": ("HistGradientBoosting", "with_current_value"), "stats": ("HistGradientBoosting", "stats_only"),
                  "catboost": ("CatBoost", "with_current_value")}
        for k, p in preds.items():
            ev = evaluate(test[TARGET], p, cur) if moved.any() else {**evaluate(test[TARGET], p, cur)}
            row = {**base, "model": labels[k][0], "features": labels[k][1], **ev}
            if k == "hgb":
                row.update(boot)
            rows.append(row)
        r = {x["model"] + "/" + x["features"]: x for x in rows[-len(preds):]}
        print(f"  {pname}: n={len(test):,} changed={base['pct_changed']:.1f}% | RMSLE naive "
              f"{r['Naive (no change)/with_current_value']['RMSLE']:.3f} age "
              f"{r['Age-adjusted baseline/with_current_value']['RMSLE']:.3f} hgb "
              f"{r['HistGradientBoosting/with_current_value']['RMSLE']:.3f} stats "
              f"{r['HistGradientBoosting/stats_only']['RMSLE']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / f"e22_part_{target_def}_{h}.csv", index=False)
    print(f"saved e22_part_{target_def}_{h}.csv", flush=True)


def merge():
    parts = sorted(OUT.glob("e22_part_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(OUT / "e22_true_short_horizons.csv", index=False)
    print(f"merged {len(parts)} parts, {len(df)} rows -> e22_true_short_horizons.csv")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "run":
        run(int(sys.argv[2]), sys.argv[3])
    elif cmd == "merge":
        merge()
