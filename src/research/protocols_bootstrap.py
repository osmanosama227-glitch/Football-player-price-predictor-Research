"""Paired bootstrap for the three evaluation protocols (A known / B player-disjoint / C newly observed) at 365 days.
Needs short_horizons_scouting.py (protocol definitions). Output: results/e15b_protocol_bootstrap.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import short_horizons_scouting as S
from experiments import load_split, age_baseline_predict, boot_vs, OUT

df, train_known, test_known, cutoff = S.load_split(365)
rng = np.random.default_rng(S.SEED)
players = df["player_id"].unique()
test_players = set(rng.choice(players, size=int(round(len(players) * 0.20)), replace=False))
train_dis = df[(df["target_date"] <= cutoff) & (~df["player_id"].isin(test_players))].reset_index(drop=True)
test_dis = df[(df["date"] > cutoff) & (df["player_id"].isin(test_players))].reset_index(drop=True)
first_seen = df.groupby("player_id")["date"].min()
new_players = set(first_seen[first_seen > cutoff].index)
test_new = df[(df["date"] > cutoff) & (df["player_id"].isin(new_players))].reset_index(drop=True)
rows = []
for name, tr, te in [("A known-player", train_known, test_known), ("B player-disjoint", train_dis, test_dis), ("C newly observed", train_known, test_new)]:
    cur = te["current_value_eur"].to_numpy(float); y = te["future_value_eur"]
    p_gb = np.clip(S._fit_predict(tr, te, "HistGradientBoosting", "with_current_value"), 0, None)
    p_age = np.clip(age_baseline_predict(tr, te), 0, None)
    p_so = np.clip(S._fit_predict(tr, te, "HistGradientBoosting", "stats_only"), 0, None)
    for a, pa, b, pb in [("HistGB", p_gb, "no change", cur), ("HistGB", p_gb, "age baseline", p_age), ("HistGB stats-only", p_so, "no change", cur)]:
        r = boot_vs(y, cur, pa, pb)
        rows.append({"protocol": name, "n_test": len(te), "a": a, "b": b, "dRMSLE": r["d_RMSLE_mean"], "lo95": r["d_RMSLE_lo95"], "hi95": r["d_RMSLE_hi95"]})
    print(name, len(te), flush=True)
res = pd.DataFrame(rows); res.round(4).to_csv(OUT / "e15b_protocol_bootstrap.csv", index=False); print(res.round(4).to_string(index=False))
