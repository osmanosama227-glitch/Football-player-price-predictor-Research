"""SHAP for ONE player, by name or id — CLI version of the explorer.

Usage, from the football2 folder on the laptop:
    python src/research/shap_player.py --player "Bukayo Saka"
    python src/research/shap_player.py --player-id 433177
    python src/research/shap_player.py --player "Haaland" --list

The player is looked up in the 12-month dataset (dataset.csv, 66,192 rows).
Every row there has a known future value, so the output can show
predicted vs actual. If the player has several rows (several years),
the latest reference date is used, and all their rows are listed.

Outputs (results/):
    shap_player_<player_id>.csv   — top-10 SHAP features for that row
    shap_player_<player_id>.png   — waterfall, short title (no truncation)

The model is the same XGBoost 12-month forecaster as e6/e6b, trained
on the purged temporal train split. SHAP values are in log-ratio
units: how much each feature pushes log(future / current value).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import RAW, PROCESSED  # noqa: E402
from train import FEATURE_SETS, CAT, TARGET  # noqa: E402
from experiments import OUT, load_split, estimators, make_pipe, _group_of  # noqa: E402


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_") or "player"


def load_players_with_names():
    df = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    names = pd.read_csv(RAW / "players.csv.gz", usecols=["player_id", "name"])
    df = df.merge(names, on="player_id", how="left")
    return df


def find_player(df, player=None, player_id=None):
    if player_id is not None:
        rows = df[df["player_id"] == int(player_id)]
        if rows.empty:
            print(f"No player with id {player_id} in dataset.csv")
            return None
        return rows
    q = str(player).strip().lower()
    exact = df[df["name"].str.lower() == q]
    if not exact.empty:
        return exact
    contains = df[df["name"].str.lower().str.contains(q, regex=False, na=False)]
    if contains.empty:
        print(f'No player matching "{player}" in dataset.csv')
        return None
    ids = contains[["player_id", "name"]].drop_duplicates().sort_values("name")
    if len(ids) > 1:
        print(f'More than one player matches "{player}":')
        for _, r in ids.head(15).iterrows():
            print(f"  {int(r['player_id'])}  {r['name']}")
        print("Re-run with the exact name, or with --player-id <id>.")
        return None
    return contains


def shap_for_row(row, horizon_days=365):
    """Fit the e6 XGBoost model and return (fig, detail_df, summary dict)."""
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, train, _, _ = load_split(horizon_days)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["XGBoost"], num, CAT, True).fit(
        train[num + CAT], train[TARGET])
    inner = pipe.estimator_
    pre = inner.named_steps["pre"]
    mdl = inner.named_steps["model"]
    Xt = pre.transform(row[num + CAT])
    names = pre.get_feature_names_out()
    sv = shap.TreeExplainer(mdl).shap_values(Xt)
    groups = [_group_of(n, CAT) for n in names]
    G = pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T
    imp = G.abs().mean().sort_values(ascending=False)
    base_value = float(np.ravel(shap.TreeExplainer(mdl).expected_value)[0])
    feats = [c for c in imp.index[:10]]
    r = row.iloc[0]
    cur = float(r["current_value_eur"])
    actual = float(r[TARGET])
    pred = float(np.clip(pipe.predict(row[num + CAT]), 0, None)[0])
    e = shap.Explanation(
        values=G.iloc[0][feats].values, base_values=base_value,
        data=[str(r[f]) if f in row.columns else "" for f in feats],
        feature_names=feats)
    fig = plt.figure(figsize=(10, 5))
    shap.plots.waterfall(e, show=False)
    plt.title(f"{r['name']}  |  age {r['age']:.0f}", fontsize=12)
    fig.tight_layout()
    detail = pd.DataFrame([{
        "player_id": int(r["player_id"]), "name": r["name"],
        "date": str(r["date"].date()), "age": float(r["age"]),
        "current_value_eur": cur, "predicted_value_eur": pred,
        "actual_future_value_eur": actual,
        "feature": f, "shap_log_ratio": float(G.iloc[0][f]),
        "feature_value": str(r[f]) if f in row.columns else "",
    } for f in feats])
    summary = {"player_id": int(r["player_id"]), "name": r["name"],
               "age": float(r["age"]), "date": str(r["date"].date()),
               "current_value_eur": cur, "predicted_value_eur": pred,
               "actual_future_value_eur": actual,
               "pred_vs_actual_pct": float((pred - actual) / actual * 100)}
    return fig, detail, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--player", default=None)
    ap.add_argument("--player-id", type=int, default=None)
    ap.add_argument("--list", action="store_true",
                    help="list all rows for the matched player and stop")
    args = ap.parse_args()
    if args.player is None and args.player_id is None:
        ap.error("give --player \"Name\" or --player-id <id>")
    df = load_players_with_names()
    rows = find_player(df, args.player, args.player_id)
    if rows is None:
        return 2
    rows = rows.sort_values("date")
    if args.list or len(rows) > 1:
        print(f"{rows.iloc[0]['name']} (id {int(rows.iloc[0]['player_id'])}),"
              f" {len(rows)} rows in dataset.csv:")
        for _, r in rows.iterrows():
            print(f"  {r['date'].date()}  current {r['current_value_eur']:,.0f}"
                  f"  -> future {r[TARGET]:,.0f}  age {r['age']:.1f}"
                  f"  {r['position']} / {r['league']}")
    row = rows.sort_values("date").tail(1)
    if args.list:
        print("Latest row above is the one SHAP would use. Re-run without --list.")
        return 0
    fig, detail, summary = shap_for_row(row)
    pid = summary["player_id"]
    png = OUT / f"shap_player_{pid}.png"
    csv = OUT / f"shap_player_{pid}.csv"
    fig.savefig(png, dpi=170)
    detail.round(5).to_csv(csv, index=False)
    print(f"{summary['name']} (id {pid}), {summary['date']}, age {summary['age']:.1f}")
    print(f"  current {summary['current_value_eur']:,.0f} EUR"
          f" -> predicted {summary['predicted_value_eur']:,.0f} EUR"
          f" | actual {summary['actual_future_value_eur']:,.0f} EUR"
          f" ({summary['pred_vs_actual_pct']:+.1f}% vs actual)")
    print(f"  top push: {detail.iloc[0]['feature']} "
          f"{detail.iloc[0]['shap_log_ratio']:+.3f}")
    print(f"  saved {png} and {csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
