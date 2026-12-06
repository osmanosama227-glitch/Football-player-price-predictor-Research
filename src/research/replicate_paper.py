"""Replicate the Eissa & Shiha (ITC-Egypt 2026) setting on its own datasets and test for leakage.
python src/research/replicate_paper.py e8   (FE005322 'final_data.csv')
python src/research/replicate_paper.py e9   (SoFIFA 2019, N=491)
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "results"
OUT.mkdir(exist_ok=True)
SEEDS = [42, 0, 1, 2, 3]


def fit_eval(X, y, cats, seed, iters=600):
    tr, te = train_test_split(X.index, test_size=0.2, random_state=seed)
    m = CatBoostRegressor(iterations=iters, depth=6, learning_rate=0.08, verbose=0, thread_count=1,
                          random_seed=42, cat_features=cats).fit(X.loc[tr], y[tr])
    p = np.clip(m.predict(X.loc[te]), 0, None); yt = y[te]
    return {"R2": r2_score(yt, p), "MAE": mean_absolute_error(yt, p), "RMSE": mean_squared_error(yt, p) ** 0.5,
            "NMAE_pct": 100 * mean_absolute_error(yt, p) / yt.mean()}, te, p


def summarize(rows):
    df = pd.DataFrame(rows)
    g = df.groupby("config", sort=False)
    out = g.agg(R2_mean=("R2", "mean"), R2_sd=("R2", "std"), MAE_mean=("MAE", "mean"), NMAE_pct=("NMAE_pct", "mean"),
                RMSE_mean=("RMSE", "mean")).reset_index()
    seed42 = df[df.seed == 42].set_index("config")[["R2", "MAE"]].rename(columns={"R2": "R2_seed42", "MAE": "MAE_seed42"})
    return out.merge(seed42, left_on="config", right_index=True)


def e8():
    d = pd.read_csv(RAW / "fe005322_final_data.csv")
    y = d["current_value"].astype(float)
    pd.DataFrame([{"n_players": len(d), "mean_value": y.mean(), "max_value": y.max(),
                   "share_at_peak": (d["current_value"] >= d["highest_value"]).mean(),
                   "share_within_80pct_of_peak": (d["current_value"] >= 0.8 * d["highest_value"]).mean()}]
                 ).round(4).to_csv(OUT / "e8_dataset_stats.csv", index=False)
    ids, cats_all = ["player", "name"], ["player", "team", "name", "position"]
    feats = [c for c in d.columns if c != "current_value"]
    cfg = {
        "A. Paper setup (all 21 features)": feats,
        "B. minus highest_value": [c for c in feats if c != "highest_value"],
        "C. minus identifiers (player, name)": [c for c in feats if c not in ids],
        "D. minus highest_value and identifiers": [c for c in feats if c not in ids + ["highest_value"]],
    }
    rows, diag = [], []
    for name, f in cfg.items():
        cats = [c for c in cats_all if c in f]
        for s in SEEDS:
            t0 = time.time(); r, te, p = fit_eval(d[f], y, cats, s); rows.append({"config": name, "seed": s, **r})
            if s == 42 and name.startswith(("A.", "B.", "D.")):
                yt = y[te].values; pk = (d.loc[te, "current_value"] >= d.loc[te, "highest_value"]).values
                for grp, mk in [("at_peak (current = highest)", pk), ("below_peak", ~pk)]:
                    diag.append({"config": name, "group": grp, "n": int(mk.sum()), "MAE": mean_absolute_error(yt[mk], p[mk]),
                                 "median_abs_pct_err": float(np.median(np.abs(p[mk] - yt[mk]) / np.maximum(yt[mk], 1)) * 100)})
        print(name, f"done R2={np.mean([r_['R2'] for r_ in rows if r_['config']==name]):.4f}", flush=True)
    # no-ML baseline: predict current = highest
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42)
    base = {"config": "No model: predict current = highest_value", "seed": 42,
            "R2": r2_score(y[te], d.loc[te, "highest_value"]), "MAE": mean_absolute_error(y[te], d.loc[te, "highest_value"]),
            "RMSE": mean_squared_error(y[te], d.loc[te, "highest_value"]) ** 0.5,
            "NMAE_pct": 100 * mean_absolute_error(y[te], d.loc[te, "highest_value"]) / y[te].mean()}
    rows.append(base)
    res = summarize(rows); res.round(4).to_csv(OUT / "e8_fe005322.csv", index=False)
    pd.DataFrame(diag).round(3).to_csv(OUT / "e8_peak_diagnostic.csv", index=False)
    print(res.round(4).to_string(index=False)); print(pd.DataFrame(diag).round(2).to_string(index=False))


def _money(v):
    v = str(v).replace("€", "").strip().upper()
    mult = 1e6 if v.endswith("M") else 1e3 if v.endswith("K") else 1
    return float(v.rstrip("MK") or 0) * mult


def e9():
    s = pd.read_excel(RAW / "sofifa2019.xlsx")
    y = s["Value"].map(_money)
    drop = ["Unnamed:_0", "ID", "Name", "Value"]
    X = s.drop(columns=drop).copy()
    if "Height" in X and not pd.api.types.is_numeric_dtype(X["Height"]):    # e.g. 6'1 -> cm
        ft = X["Height"].astype(str).str.extract(r"(\d+)'(\d+)").astype(float)
        X["Height"] = (ft[0] * 12 + ft[1]) * 2.54
    if "Weight" in X and not pd.api.types.is_numeric_dtype(X["Weight"]):    # e.g. 165lbs
        X["Weight"] = pd.to_numeric(X["Weight"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    if "Minutes_Played" in X and not pd.api.types.is_numeric_dtype(X["Minutes_Played"]):
        X["Minutes_Played"] = pd.to_numeric(X["Minutes_Played"].astype(str).str.replace(",", "").str.extract(r"([\d.]+)")[0], errors="coerce")
    cats = [c for c in ["Nationality", "Club", "Preferred_Foot"] if c in X]
    for c in cats:
        X[c] = X[c].fillna("unknown").astype(str)
    print("target:", y.describe().round(0).to_dict())
    pd.DataFrame([{"n_players": len(s), "n_columns": s.shape[1], "mean_value": y.mean(),
                   "spearman_value_overall": s["Overall"].corr(y, method="spearman")}]).round(4).to_csv(OUT / "e9_dataset_stats.csv", index=False)
    rating = ["Overall", "Potential"]
    cfg = {
        "A. All 49 features (index, ID, name removed)": list(X.columns),
        "B. minus Overall & Potential": [c for c in X.columns if c not in rating],
        "C. minus Overall, Potential, International_Reputation": [c for c in X.columns if c not in rating + ["International_Reputation"]],
        "D. only Overall + Potential + Age": ["Overall", "Potential", "Age"],
        "E. only Overall": ["Overall"],
    }
    rows = []
    for name, f in cfg.items():
        c = [k for k in cats if k in f]
        for sd in SEEDS:
            r, te, p = fit_eval(X[f], y, c, sd, iters=500); rows.append({"config": name, "seed": sd, **r})
        print(name, f"R2={np.mean([r_['R2'] for r_ in rows if r_['config']==name]):.4f}", flush=True)
    # A2: all 52 non-target columns as in the original paper (index and ID numeric, name categorical)
    X52 = X.copy(); X52["Unnamed:_0"] = s["Unnamed:_0"]; X52["ID"] = s["ID"]; X52["Name"] = s["Name"].fillna("unknown").astype(str)
    c52 = cats + ["Name"]; name52 = "A2. All 52 columns incl. index, ID, name (as in Eissa & Shiha)"
    for sd in SEEDS:
        r, te, p = fit_eval(X52, y, c52, sd, iters=500); rows.append({"config": name52, "seed": sd, **r})
    print(name52, f"R2={np.mean([r_['R2'] for r_ in rows if r_['config']==name52]):.4f}", flush=True)
    res = summarize(rows); res.round(4).to_csv(OUT / "e9_sofifa.csv", index=False)
    print(res.round(4).to_string(index=False))
    print("Spearman(Value, Overall) = %.3f" % s["Overall"].corr(y, method="spearman"))


def e12():
    """Exact protocol of Eissa & Shiha [1]: CatBoost, 1000 iterations, depth 6, early stopping (100 rounds) on the TEST set.
    Compared with (B) no early stopping and (C) early stopping on a validation split taken from the training data."""
    d = pd.read_csv(RAW / "fe005322_final_data.csv")
    y = d["current_value"].astype(float); X = d.drop(columns=["current_value"])
    cats = ["player", "team", "name", "position"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.15, random_state=1)
    runs = [("A. early stopping on the test set (protocol of [1])", Xtr, ytr, (Xte, yte)),
            ("B. no early stopping, 1000 iterations", Xtr, ytr, None),
            ("C. early stopping on a validation split of the training data", Xa, ya, (Xv, yv))]
    rows = []
    for name, Xa_, ya_, ev in runs:
        m = CatBoostRegressor(iterations=1000, depth=6, verbose=0, thread_count=1, random_seed=42, cat_features=cats)
        m.fit(Xa_, ya_, eval_set=ev, early_stopping_rounds=100 if ev else None)
        p = m.predict(Xte)
        rows.append({"protocol": name, "learning_rate": m.get_all_params()["learning_rate"], "best_iteration": m.get_best_iteration(),
                     "trees": m.tree_count_, "R2": r2_score(yte, p), "MAE": mean_absolute_error(yte, p),
                     "RMSE": mean_squared_error(yte, p) ** 0.5})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "e12_eissa_protocol.csv", index=False)


if __name__ == "__main__":
    {"e8": e8, "e9": e9, "e12": e12}[sys.argv[1]]()
