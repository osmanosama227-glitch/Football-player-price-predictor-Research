"""Research experiments.  Usage:  python src/research/experiments.py e1|e2|e3

e1: replicate the 'current value from a snapshot, random split' setting, with/without peak value
e2: 12-month (and 6/24-month) forecasting benchmark with a purged time split + bootstrap CIs
e3: hyper-parameter tuning (time-series CV) for HGB / XGBoost / CatBoost
e10: age-adjusted baseline (+ paired bootstrap of gradient boosting vs. that baseline)
e13: error breakdown by age band, value band, league group and position
e14: robustness to the sampling rule (first instead of last valuation of each calendar year)
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from config import RAW, PROCESSED, ROOT                      # noqa: E402
from train import make_pipeline, evaluate, FEATURE_SETS, CAT, TARGET   # noqa: E402

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor   # noqa: E402
from sklearn.linear_model import Ridge                        # noqa: E402
from sklearn.metrics import r2_score, mean_absolute_error, make_scorer  # noqa: E402
from sklearn.model_selection import RandomizedSearchCV, train_test_split  # noqa: E402
from xgboost import XGBRegressor                              # noqa: E402
from catboost import CatBoostRegressor                        # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
SEED = 42


# ------------------------------------------------------------------ E1
def e1():
    p = pd.read_csv(RAW / "players.csv.gz", usecols=[
        "player_id", "date_of_birth", "height_in_cm", "position", "sub_position", "foot",
        "market_value_in_eur", "highest_market_value_in_eur", "current_club_domestic_competition_id"],
        parse_dates=["date_of_birth"])
    a = pd.read_csv(RAW / "appearances.csv.gz", usecols=[
        "player_id", "goals", "assists", "minutes_played", "yellow_cards", "red_cards"])
    g = a.groupby("player_id").agg(goals=("goals", "sum"), assists=("assists", "sum"),
                                   minutes=("minutes_played", "sum"), apps=("goals", "size"),
                                   yellow=("yellow_cards", "sum"), red=("red_cards", "sum")).reset_index()
    d = p.merge(g, on="player_id").dropna(subset=["market_value_in_eur", "highest_market_value_in_eur", "date_of_birth"])
    d = d[d.market_value_in_eur > 0].reset_index(drop=True)
    d["age"] = (pd.Timestamp("2026-06-15") - d.date_of_birth).dt.days / 365.25
    d = d.rename(columns={"current_club_domestic_competition_id": "league", "highest_market_value_in_eur": "peak_value"})
    cats = ["position", "sub_position", "foot", "league"]
    for c in cats:
        d[c] = d[c].fillna("unknown").astype(str)
    base = ["age", "height_in_cm", "goals", "assists", "minutes", "apps", "yellow", "red"] + cats
    y = d["market_value_in_eur"]
    at_peak = (d.market_value_in_eur >= d.peak_value)
    print(f"players={len(d)}  at_peak={at_peak.mean():.3f}")
    pd.DataFrame([{"n_players": len(d), "share_at_peak": at_peak.mean()}]).round(4).to_csv(OUT / "e1_peak_share.csv", index=False)
    tr, te = train_test_split(d.index, test_size=0.2, random_state=SEED)   # same seed as the paper
    rows, preds = [], {}
    for fs_name, feats in [("without_peak_value", base), ("with_peak_value", base + ["peak_value"])]:
        Xtr, Xte = d.loc[tr, feats].copy(), d.loc[te, feats].copy()
        cat_in = [c for c in cats if c in feats]
        models = {}
        # Random Forest (one-hot)
        Xtr_o, Xte_o = pd.get_dummies(Xtr, columns=cat_in), pd.get_dummies(Xte, columns=cat_in)
        Xte_o = Xte_o.reindex(columns=Xtr_o.columns, fill_value=0)
        models["Random Forest"] = (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1), Xtr_o, Xte_o, {})
        # HGB (native categories)
        Xtr_c, Xte_c = Xtr.copy(), Xte.copy()
        for c in cat_in:
            cat = pd.CategoricalDtype(sorted(d[c].unique()))
            Xtr_c[c], Xte_c[c] = Xtr_c[c].astype(cat), Xte_c[c].astype(cat)
        models["HistGradientBoosting"] = (HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, categorical_features="from_dtype", random_state=SEED), Xtr_c, Xte_c, {})
        models["XGBoost"] = (XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=10, tree_method="hist", enable_categorical=True, n_jobs=1, random_state=SEED), Xtr_c, Xte_c, {})
        models["CatBoost"] = (CatBoostRegressor(iterations=600, depth=6, learning_rate=0.08, verbose=0, thread_count=1, random_seed=SEED, cat_features=cat_in), Xtr, Xte, {})
        for name, (m, A, B, kw) in models.items():
            t0 = time.time(); m.fit(A, y[tr]); pr = np.clip(m.predict(B), 0, None)
            yt = y[te]
            rows.append({"features": fs_name, "model": name, "R2": r2_score(yt, pr),
                         "MAE_eur": mean_absolute_error(yt, pr), "NMAE_pct": 100 * mean_absolute_error(yt, pr) / yt.mean(),
                         "mean_value": yt.mean(), "n_test": len(yt),
                         "share_test_at_peak": at_peak[te].mean()})
            preds[(fs_name, name)] = pr
            print(fs_name, name, f"R2={rows[-1]['R2']:.4f} MAE={rows[-1]['MAE_eur']:,.0f} ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "e1_replication.csv", index=False)
    # leakage diagnostic: how good is the with-peak model on players currently AT their peak?
    diag = []
    pk = at_peak[te].values
    for name in ["CatBoost", "XGBoost", "HistGradientBoosting", "Random Forest"]:
        for fs_name in ["without_peak_value", "with_peak_value"]:
            pr = preds[(fs_name, name)]; yt = y[te].values
            for grp, mask in [("at_peak", pk), ("below_peak", ~pk)]:
                diag.append({"model": name, "features": fs_name, "group": grp, "n": int(mask.sum()),
                             "R2": r2_score(yt[mask], pr[mask]), "MAE_eur": mean_absolute_error(yt[mask], pr[mask]),
                             "median_abs_pct_err": float(np.median(np.abs(pr[mask] - yt[mask]) / yt[mask]) * 100)})
    pd.DataFrame(diag).round(4).to_csv(OUT / "e1_peak_diagnostic.csv", index=False)
    print(pd.DataFrame(diag).round(3).to_string(index=False))


# ------------------------------------------------------------------ helpers for E2/E3
def load_split(h):
    path = PROCESSED / ("dataset.csv" if h == 365 else f"dataset_h{h}.csv")
    if not path.exists():
        env = {**os.environ, "HORIZON_DAYS": str(h)}
        subprocess.run([sys.executable, str(SRC / "build_dataset.py")], check=True, env=env, cwd=str(ROOT))
    df = pd.read_csv(path, parse_dates=["date", "target_date"])
    cutoff = df["date"].max() - pd.Timedelta(days=365)
    return df, df[df["target_date"] <= cutoff].reset_index(drop=True), df[df["date"] > cutoff].reset_index(drop=True), cutoff


def estimators():
    return {
        "Ridge": Ridge(alpha=10),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=10, tree_method="hist", n_jobs=1, random_state=SEED),
        "CatBoost": CatBoostRegressor(iterations=500, depth=6, learning_rate=0.06, verbose=0, thread_count=1, random_seed=SEED),
    }


def rmsle(y, p):
    return float(np.sqrt(np.mean((np.log1p(np.asarray(y)) - np.log1p(np.clip(np.asarray(p), 0, None))) ** 2)))


def bootstrap(y, cur, p_model, n=1000, seed=0):
    """Paired bootstrap: model vs naive (no change). Returns mean difference and 95% CI."""
    rng = np.random.default_rng(seed)
    y, cur, pm = np.asarray(y, float), np.asarray(cur, float), np.clip(np.asarray(p_model, float), 0, None)
    N = len(y); out = {"d_MAE": [], "d_RMSLE": [], "dir_acc": [], "dir_acc_naive_majority": []}
    moved_all = y != cur
    for _ in range(n):
        i = rng.integers(0, N, N)
        yy, cc, pp = y[i], cur[i], pm[i]
        out["d_MAE"].append(np.mean(np.abs(pp - yy)) - np.mean(np.abs(cc - yy)))
        out["d_RMSLE"].append(rmsle(yy, pp) - rmsle(yy, cc))
        mv = yy != cc
        out["dir_acc"].append(np.mean((pp[mv] > cc[mv]) == (yy[mv] > cc[mv])))
        out["dir_acc_naive_majority"].append(np.mean(yy[mv] < cc[mv]))
    res = {}
    for k, v in out.items():
        v = np.array(v); res[k] = (float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return res


# ------------------------------------------------------------------ E2
def e2(horizons=(182, 365, 730)):
    rows, boots = [], []
    for h in horizons:
        df, train, test, cutoff = load_split(h)
        print(f"\nhorizon {h}d: train {len(train):,} test {len(test):,} cutoff {cutoff.date()}", flush=True)
        cur = test["current_value_eur"].values.astype(float)
        rows.append({"horizon_days": h, "features": "with_current_value", "model": "Naive (no change)", **evaluate(test[TARGET], cur, cur),
                     "n_train": len(train), "n_test": len(test), "mean_future_value": test[TARGET].mean()})
        best = None
        for name, est in estimators().items():
            num = FEATURE_SETS["with_current_value"]
            pipe = make_pipeline(est, num, growth=True).fit(train[num + CAT], train[TARGET])
            pr = np.clip(pipe.predict(test[num + CAT]), 0, None)
            r = {"horizon_days": h, "features": "with_current_value", "model": name, **evaluate(test[TARGET], pr, cur),
                 "n_train": len(train), "n_test": len(test), "mean_future_value": test[TARGET].mean()}
            rows.append(r); print(name, f"MAE={r['MAE_eur']:,.0f} RMSLE={r['RMSLE']:.3f} dir={r['direction_acc_pct']:.1f}", flush=True)
            if best is None or r["RMSLE"] < best[0]:
                best = (r["RMSLE"], name, pr)
        # stats-only reference (HGB)
        num = FEATURE_SETS["stats_only"]
        pipe = make_pipeline(estimators()["HistGradientBoosting"], num, growth=False).fit(train[num + CAT], train[TARGET])
        pr = np.clip(pipe.predict(test[num + CAT]), 0, None)
        rows.append({"horizon_days": h, "features": "stats_only", "model": "HistGradientBoosting", **evaluate(test[TARGET], pr, cur),
                     "n_train": len(train), "n_test": len(test), "mean_future_value": test[TARGET].mean()})
        b = bootstrap(test[TARGET], cur, best[2])
        boots.append({"horizon_days": h, "best_model": best[1],
                      **{f"{k}_{s}": round(v[i], 4) for k, v in b.items() for i, s in enumerate(["mean", "lo95", "hi95"])}})
        print("bootstrap", boots[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(OUT / "e2_horizons.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "e2_bootstrap.csv", index=False)


# ------------------------------------------------------------------ E3
def e3(n_iter=5):
    df, train, test, cutoff = load_split(365)
    num = FEATURE_SETS["with_current_value"]
    # time-series CV on the training period only (purged expanding windows)
    qs = train["date"].quantile([0.4, 0.6, 0.8, 1.0]).values
    cv = []
    for k in range(3):
        val_start, val_end = qs[k], qs[k + 1]
        tr_idx = np.where(train["target_date"] <= val_start)[0]
        va_idx = np.where((train["date"] > val_start) & (train["date"] <= val_end))[0]
        cv.append((tr_idx, va_idx))
    print("folds:", [(len(a), len(b)) for a, b in cv], flush=True)
    scorer = make_scorer(rmsle, greater_is_better=False)
    spaces = {
        "HistGradientBoosting": {"estimator__model__learning_rate": [0.02, 0.03, 0.05, 0.08], "estimator__model__max_iter": [200, 300, 500],
                                 "estimator__model__max_leaf_nodes": [15, 31, 63], "estimator__model__min_samples_leaf": [20, 50, 100],
                                 "estimator__model__l2_regularization": [0, 1, 5, 10]},
        "XGBoost": {"estimator__model__n_estimators": [200, 400, 600], "estimator__model__max_depth": [3, 4, 6, 8],
                    "estimator__model__learning_rate": [0.03, 0.05, 0.08], "estimator__model__subsample": [0.7, 0.8, 1.0],
                    "estimator__model__colsample_bytree": [0.6, 0.8, 1.0], "estimator__model__reg_lambda": [1, 5, 10, 20],
                    "estimator__model__min_child_weight": [1, 5, 10]},
        "CatBoost": {"estimator__model__iterations": [300, 500], "estimator__model__depth": [4, 6],
                     "estimator__model__learning_rate": [0.04, 0.06, 0.1], "estimator__model__l2_leaf_reg": [1, 3, 10]},
    }
    cur = test["current_value_eur"].values.astype(float)
    rows, best_params, preds = [], {}, {}
    for name, space in spaces.items():
        t0 = time.time()
        default = make_pipeline(estimators()[name], num, growth=True).fit(train[num + CAT], train[TARGET])
        pd_ = np.clip(default.predict(test[num + CAT]), 0, None)
        rows.append({"model": name, "variant": "default", **evaluate(test[TARGET], pd_, cur)})
        rs = RandomizedSearchCV(make_pipeline(estimators()[name], num, growth=True), space, n_iter=n_iter, cv=cv,
                                scoring=scorer, random_state=SEED, n_jobs=1, refit=True)
        rs.fit(train[num + CAT], train[TARGET])
        pt = np.clip(rs.predict(test[num + CAT]), 0, None)
        rows.append({"model": name, "variant": "tuned", "cv_rmsle": -rs.best_score_, **evaluate(test[TARGET], pt, cur)})
        best_params[name] = {k.replace("estimator__model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
        preds[name] = pt
        print(name, "done", f"{time.time()-t0:.0f}s", rows[-2]["RMSLE"], "->", rows[-1]["RMSLE"], flush=True)
    rows.append({"model": "Naive (no change)", "variant": "-", **evaluate(test[TARGET], cur, cur)})
    pd.DataFrame(rows).round(4).to_csv(OUT / "e3_tuning.csv", index=False)
    json.dump(best_params, open(OUT / "e3_best_params.json", "w"), indent=2)
    bn = min(preds, key=lambda k: rmsle(test[TARGET], preds[k]))
    b = bootstrap(test[TARGET], cur, preds[bn])
    pd.DataFrame([{"best_tuned_model": bn, **{f"{k}_{s}": round(v[i], 4) for k, v in b.items() for i, s in enumerate(["mean", "lo95", "hi95"])}}]).to_csv(OUT / "e3_bootstrap.csv", index=False)
    print("best tuned:", bn, b)


# ------------------------------------------------------------------ E4 / E5
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor      # noqa: E402
from sklearn.impute import SimpleImputer                                       # noqa: E402
from sklearn.pipeline import Pipeline                                          # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler                # noqa: E402
from train import BASE_NUM, VALUE_NUM                                          # noqa: E402
from modeling import GrowthRegressor                                           # noqa: E402


def make_pipe(model, num, cat, growth):
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cat))
    inner = Pipeline([("pre", ColumnTransformer(parts)), ("model", model)])
    return GrowthRegressor(inner) if growth else TransformedTargetRegressor(inner, func=np.log1p, inverse_func=np.expm1)


def boot_diff(y, p_a, p_b, n=500, seed=1):
    """paired bootstrap of RMSLE(a) - RMSLE(b)"""
    rng = np.random.default_rng(seed); y = np.asarray(y, float)
    la = (np.log1p(y) - np.log1p(np.clip(p_a, 0, None))) ** 2; lb = (np.log1p(y) - np.log1p(np.clip(p_b, 0, None))) ** 2
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); d.append(np.sqrt(la[i].mean()) - np.sqrt(lb[i].mean()))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def e4():
    df, train, test, cutoff = load_split(365)
    ALL = BASE_NUM + VALUE_NUM
    HIST = ["log_prev_value", "log_prev2_value", "days_since_prev", "value_trend"]
    PERF = ["goals", "assists", "minutes", "apps", "goals_per90", "assists_per90", "minutes_prev", "goals_prev"]
    CAREER = ["career_goals", "career_minutes", "career_apps"]
    cfg = {
        "Full model": (ALL, CAT, True),
        "- value history (keep current value)": ([c for c in ALL if c not in HIST], CAT, True),
        "- age": ([c for c in ALL if c != "age"], CAT, True),
        "- performance stats": ([c for c in ALL if c not in PERF], CAT, True),
        "- career totals": ([c for c in ALL if c not in CAREER], CAT, True),
        "- profile (height, position, foot)": ([c for c in ALL if c != "height_in_cm"], ["league"], True),
        "- league": (ALL, [c for c in CAT if c != "league"], True),
        "Current value + age only": (["log_current_value", "age"], [], True),
        "Current value only": (["log_current_value"], [], True),
        "No value information (stats only)": (BASE_NUM, CAT, False),
    }
    cur = test["current_value_eur"].values.astype(float)
    rows, preds = [], {}
    for name, (num, cat, growth) in cfg.items():
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0, random_state=SEED)
        pipe = make_pipe(m, num, cat, growth).fit(train[num + cat], train[TARGET])
        pr = np.clip(pipe.predict(test[num + cat]), 0, None); preds[name] = pr
        rows.append({"config": name, "n_features": len(num) + len(cat), **evaluate(test[TARGET], pr, cur)})
        print(name, f"RMSLE={rows[-1]['RMSLE']:.4f}", flush=True)
    rows.append({"config": "Naive (no change)", "n_features": 0, **evaluate(test[TARGET], cur, cur)})
    res = pd.DataFrame(rows)
    full = res.loc[res.config == "Full model", "RMSLE"].iloc[0]
    res["dRMSLE_vs_full"] = res["RMSLE"] - full
    ci = {n: boot_diff(test[TARGET], preds[n], preds["Full model"]) for n in preds if n != "Full model"}
    res["dRMSLE_lo95"] = res.config.map(lambda n: ci.get(n, (np.nan,) * 3)[1])
    res["dRMSLE_hi95"] = res.config.map(lambda n: ci.get(n, (np.nan,) * 3)[2])
    res.round(4).to_csv(OUT / "e4_ablation.csv", index=False)
    print(res[["config", "RMSLE", "dRMSLE_vs_full", "dRMSLE_lo95", "dRMSLE_hi95", "MAE_eur", "direction_acc_pct"]].round(4).to_string(index=False))


def e5():
    from scipy.stats import wilcoxon
    df = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    rows = []
    for Y in range(2017, 2026):
        start, end = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        train = df[df.target_date <= start]; test = df[(df.date >= start) & (df.date < end)]
        if len(test) < 300 or len(train) < 5000:
            continue
        cur = test["current_value_eur"].values.astype(float)
        rows.append({"test_year": Y, "model": "Naive (no change)", "n_train": len(train), "n_test": len(test), **evaluate(test[TARGET], cur, cur)})
        num = FEATURE_SETS["with_current_value"]
        for name in ["Ridge", "HistGradientBoosting", "CatBoost"]:
            pipe = make_pipe(estimators()[name], num, CAT, True).fit(train[num + CAT], train[TARGET])
            pr = np.clip(pipe.predict(test[num + CAT]), 0, None)
            rows.append({"test_year": Y, "model": name, "n_train": len(train), "n_test": len(test), **evaluate(test[TARGET], pr, cur)})
        num0 = FEATURE_SETS["stats_only"]
        pipe = make_pipe(estimators()["HistGradientBoosting"], num0, CAT, False).fit(train[num0 + CAT], train[TARGET])
        pr = np.clip(pipe.predict(test[num0 + CAT]), 0, None)
        rows.append({"test_year": Y, "model": "HGB stats-only", "n_train": len(train), "n_test": len(test), **evaluate(test[TARGET], pr, cur)})
        print("year", Y, "done", flush=True)
    res = pd.DataFrame(rows); res.round(4).to_csv(OUT / "e5_rolling_by_year.csv", index=False)
    piv = res.pivot(index="test_year", columns="model", values="RMSLE")
    summ = []
    for m in piv.columns:
        d = {"model": m, "RMSLE_mean": piv[m].mean(), "RMSLE_sd": piv[m].std(),
             "MAE_mean": res[res.model == m]["MAE_eur"].mean(), "dir_acc_mean": res[res.model == m]["direction_acc_pct"].mean()}
        if m != "Naive (no change)":
            d["years_beating_naive"] = int((piv[m] < piv["Naive (no change)"]).sum()); d["n_years"] = len(piv)
            d["wilcoxon_p_vs_naive"] = float(wilcoxon(piv[m], piv["Naive (no change)"]).pvalue)
        summ.append(d)
    pd.DataFrame(summ).round(4).to_csv(OUT / "e5_rolling_summary.csv", index=False)
    print(pd.DataFrame(summ).round(4).to_string(index=False))
    print(piv.round(3).to_string())


# ------------------------------------------------------------------ E6 (SHAP) / E7 (large tuning)
def _group_of(feat, cat):
    f = feat.split("__", 1)[1]
    if f.startswith("missingindicator_"):
        return f.replace("missingindicator_", "") + " (missing flag)"
    for c in cat:
        if f.startswith(c + "_"):
            return c
    return f


def e6():
    import shap, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, train, test, cutoff = load_split(365)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["XGBoost"], num, CAT, True).fit(train[num + CAT], train[TARGET])
    inner = pipe.estimator_; pre = inner.named_steps["pre"]; mdl = inner.named_steps["model"]
    samp = test.sample(2000, random_state=1).reset_index(drop=True)
    Xt = pre.transform(samp[num + CAT]); names = pre.get_feature_names_out()
    sv = shap.TreeExplainer(mdl).shap_values(Xt)
    groups = [_group_of(n, CAT) for n in names]
    G = pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T          # rows x original features
    imp = G.abs().mean().sort_values(ascending=False)
    out = pd.DataFrame({"feature": imp.index, "mean_abs_shap_log_ratio": imp.values, "share_pct": 100 * imp.values / imp.sum()})
    out.round(5).to_csv(OUT / "e6_shap_importance.csv", index=False); print(out.head(12).round(4).to_string(index=False), flush=True)
    # bar
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5)); ax.barh(top.index, top.values, color="#1F3864")
    ax.set_xlabel("mean |SHAP| (change in log future/current value)"); ax.set_title("Global importance (XGBoost, 12-month forecast)")
    fig.tight_layout(); fig.savefig(OUT / "e6_shap_bar.png", dpi=170); plt.close(fig)
    # beeswarm on numeric features
    numeric = [c for c in num if c in G.columns]
    top_num = [c for c in imp.index if c in numeric][:12]
    expl = shap.Explanation(values=G[top_num].values, data=samp[top_num].values.astype(float), feature_names=top_num)
    plt.figure(); shap.plots.beeswarm(expl, max_display=12, show=False)
    plt.gcf().set_size_inches(8, 5.5); plt.title("SHAP values per feature (numeric features)"); plt.tight_layout()
    plt.savefig(OUT / "e6_shap_beeswarm.png", dpi=170); plt.close("all")
    # dependence: age, log_current_value, value_trend
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, c in zip(axs, ["age", "log_current_value", "value_trend"]):
        ax.scatter(samp[c], G[c], s=6, alpha=0.4, color="#1F3864"); ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel(c); ax.set_ylabel("SHAP (log ratio)")
    fig.suptitle("Dependence plots"); fig.tight_layout(); fig.savefig(OUT / "e6_shap_dependence.png", dpi=170); plt.close(fig)
    # two local waterfalls (largest predicted rise / fall)
    pl = pd.read_csv(RAW / "players.csv.gz", usecols=["player_id", "name"]).set_index("player_id")["name"]
    pred_total = G.sum(axis=1)
    for tag, i in [("rise", int(pred_total.idxmax())), ("fall", int(pred_total.idxmin()))]:
        feats = [c for c in imp.index[:10]]
        e1_ = shap.Explanation(values=G.loc[i, feats].values, base_values=float(np.ravel(shap.TreeExplainer(mdl).expected_value)[0]),
                               data=[str(samp.loc[i, f]) if f in samp.columns else "" for f in feats], feature_names=feats)
        plt.figure(); shap.plots.waterfall(e1_, show=False); plt.gcf().set_size_inches(8, 4.5)
        nm = pl.get(int(samp.loc[i, "player_id"]), str(samp.loc[i, "player_id"]))
        plt.title(f"Local explanation ({tag}): {nm}, age {samp.loc[i, 'age']:.0f}"); plt.tight_layout()
        plt.savefig(OUT / f"e6_shap_waterfall_{tag}.png", dpi=170); plt.close("all")
    print("e6 done", flush=True)


def e7(n_iter_map=None):
    n_iter_map = n_iter_map or {"HistGradientBoosting": 40, "XGBoost": 40, "CatBoost": 30}
    df, train, test, cutoff = load_split(365)
    num = FEATURE_SETS["with_current_value"]
    qs = train["date"].quantile([0.4, 0.6, 0.8, 1.0]).values
    cv = []
    for k in range(3):
        vs, ve = qs[k], qs[k + 1]
        cv.append((np.where(train["target_date"] <= vs)[0], np.where((train["date"] > vs) & (train["date"] <= ve))[0]))
    scorer = make_scorer(rmsle, greater_is_better=False)
    P = "estimator__model__"
    spaces = {
        "HistGradientBoosting": {P + "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.12], P + "max_iter": [150, 250, 400, 600],
                                 P + "max_leaf_nodes": [8, 15, 31, 63], P + "min_samples_leaf": [20, 50, 100, 200],
                                 P + "l2_regularization": [0, 1, 5, 10, 30]},
        "XGBoost": {P + "n_estimators": [150, 300, 500, 800], P + "max_depth": [2, 3, 4, 6, 8],
                    P + "learning_rate": [0.02, 0.03, 0.05, 0.08], P + "subsample": [0.6, 0.7, 0.8, 1.0],
                    P + "colsample_bytree": [0.5, 0.7, 0.9, 1.0], P + "reg_lambda": [1, 5, 10, 30],
                    P + "min_child_weight": [1, 5, 10, 20]},
        "CatBoost": {P + "iterations": [300, 500, 800], P + "depth": [4, 6, 8],
                     P + "learning_rate": [0.03, 0.05, 0.08, 0.12], P + "l2_leaf_reg": [1, 3, 10, 30]},
    }
    cur = test["current_value_eur"].values.astype(float)
    rows, best_params = [], {}
    for name, space in spaces.items():
        t0 = time.time(); n = n_iter_map[name]
        default = make_pipe(estimators()[name], num, CAT, True).fit(train[num + CAT], train[TARGET])
        pdef = np.clip(default.predict(test[num + CAT]), 0, None)
        rs = RandomizedSearchCV(make_pipe(estimators()[name], num, CAT, True), space, n_iter=n, cv=cv, scoring=scorer,
                                random_state=SEED, n_jobs=1, refit=True).fit(train[num + CAT], train[TARGET])
        ptun = np.clip(rs.predict(test[num + CAT]), 0, None)
        cvr = pd.DataFrame(rs.cv_results_); cvr["cv_rmsle"] = -cvr["mean_test_score"]
        cvr[["params", "cv_rmsle", "std_test_score"]].sort_values("cv_rmsle").to_csv(OUT / f"e7_cv_{name}.csv", index=False)
        d, lo, hi = boot_diff(test[TARGET], ptun, pdef)
        ed, et = evaluate(test[TARGET], pdef, cur), evaluate(test[TARGET], ptun, cur)
        rows.append({"model": name, "n_candidates": len(cvr), "cv_rmsle_best": cvr.cv_rmsle.min(), "cv_rmsle_median": cvr.cv_rmsle.median(),
                     "cv_rmsle_worst": cvr.cv_rmsle.max(), "test_rmsle_default": ed["RMSLE"], "test_rmsle_tuned": et["RMSLE"],
                     "tuned_minus_default": d, "ci_lo95": lo, "ci_hi95": hi, "test_mae_default": ed["MAE_eur"], "test_mae_tuned": et["MAE_eur"],
                     "dir_acc_default": ed["direction_acc_pct"], "dir_acc_tuned": et["direction_acc_pct"], "minutes": (time.time() - t0) / 60})
        best_params[name] = {k.replace(P, ""): (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
        print(name, "done", round((time.time() - t0) / 60, 1), "min", {k: round(v, 4) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
        pd.DataFrame(rows).round(4).to_csv(OUT / "e7_tuning_large.csv", index=False)
    json.dump(best_params, open(OUT / "e7_best_params.json", "w"), indent=2)


def age_baseline_predict(train, test, min_n=30):
    """Median log-growth per age rounded to the nearest year (fitted on training rows); bins with < min_n rows use the global median."""
    g = np.log1p(train[TARGET]) - np.log1p(train["current_value_eur"])
    st = g.groupby(np.round(train["age"]).astype(int)).agg(["median", "size"])
    glob = float(g.median())
    med = {a: (m if n >= min_n else glob) for a, (m, n) in st.iterrows()}
    growth = np.round(test["age"]).astype(int).map(med).fillna(glob).to_numpy()
    return np.expm1(np.log1p(test["current_value_eur"].to_numpy(float)) + growth)


def e10(horizons=(182, 365, 730)):
    """Age-adjusted persistence baseline at each horizon, plus per-year rolling results at 12 months."""
    rows = []
    for h in horizons:
        df, train, test, cutoff = load_split(h)
        cur = test["current_value_eur"].values.astype(float)
        pr = np.clip(age_baseline_predict(train, test), 0, None)
        rows.append({"horizon_days": h, "year": "main split", "model": "Age-adjusted baseline", **evaluate(test[TARGET], pr, cur),
                     "n_train": len(train), "n_test": len(test)})
    df = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    for Y in range(2017, 2025):
        a, b = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr, te = df[df.target_date <= a], df[(df.date >= a) & (df.date < b)]
        cur = te["current_value_eur"].values.astype(float)
        pr = np.clip(age_baseline_predict(tr, te), 0, None)
        rows.append({"horizon_days": 365, "year": Y, "model": "Age-adjusted baseline", **evaluate(te[TARGET], pr, cur),
                     "n_train": len(tr), "n_test": len(te)})
    res = pd.DataFrame(rows); res.round(4).to_csv(OUT / "e10_age_baseline.csv", index=False)
    print(res[["horizon_days", "year", "MAE_eur", "RMSLE", "direction_acc_pct"]].round(4).to_string(index=False))
    e10_bootstrap()


def boot_vs(y, cur, p_a, p_b, n=1000, seed=0):
    """Paired bootstrap of model a minus model b (negative = a is better): MAE, RMSLE and direction accuracy."""
    rng = np.random.default_rng(seed)
    y, cur = np.asarray(y, float), np.asarray(cur, float)
    pa, pb = np.clip(np.asarray(p_a, float), 0, None), np.clip(np.asarray(p_b, float), 0, None)
    out = {"d_MAE": [], "d_RMSLE": [], "d_dir_acc_pct": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y)); yy, cc, a, b = y[i], cur[i], pa[i], pb[i]
        out["d_MAE"].append(np.mean(np.abs(a - yy)) - np.mean(np.abs(b - yy)))
        out["d_RMSLE"].append(rmsle(yy, a) - rmsle(yy, b))
        mv = yy != cc
        out["d_dir_acc_pct"].append(100 * (np.mean((a[mv] > cc[mv]) == (yy[mv] > cc[mv])) - np.mean((b[mv] > cc[mv]) == (yy[mv] > cc[mv]))))
    return {f"{k}_{s}": round(float(f(np.array(v))), 4) for k, v in out.items()
            for s, f in [("mean", np.mean), ("lo95", lambda x: np.percentile(x, 2.5)), ("hi95", lambda x: np.percentile(x, 97.5))]}


def e10_bootstrap(h=365):
    """Gradient boosting (HistGradientBoosting) minus the age-adjusted baseline, 12-month main split, paired bootstrap."""
    df, train, test, cutoff = load_split(h)
    cur = test["current_value_eur"].values.astype(float)
    p_age = np.clip(age_baseline_predict(train, test), 0, None)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["HistGradientBoosting"], num, CAT, True).fit(train[num + CAT], train[TARGET])
    p_gb = np.clip(pipe.predict(test[num + CAT]), 0, None)
    res = {"horizon_days": h, "comparison": "HistGradientBoosting minus age-adjusted baseline", "n_test": len(test),
           **boot_vs(test[TARGET], cur, p_gb, p_age)}
    pd.DataFrame([res]).to_csv(OUT / "e10_bootstrap_vs_age.csv", index=False); print(res)


def e11(horizons=(182, 365, 730)):
    """Sample counts per horizon: all, train, test, purged (reference <= cutoff but target > cutoff)."""
    rows = []
    for h in horizons:
        df, train, test, cutoff = load_split(h)
        rows.append({"horizon_days": h, "n_all": len(df), "n_train": len(train), "n_test": len(test),
                     "n_purged": len(df) - len(train) - len(test), "cutoff": cutoff.date(),
                     "players_in_dataset": df["player_id"].nunique()})
    pd.DataFrame(rows).to_csv(OUT / "e11_split_counts.csv", index=False); print(pd.DataFrame(rows).to_string(index=False))


def _split_frame(df):
    cutoff = df["date"].max() - pd.Timedelta(days=365)
    return df[df["target_date"] <= cutoff].reset_index(drop=True), df[df["date"] > cutoff].reset_index(drop=True), cutoff


def _benchmark_predictions(train, test):
    """Naive, age-adjusted baseline and gradient boosting predictions on the test set (12-month features)."""
    num = FEATURE_SETS["with_current_value"]
    preds = {"Naive (no change)": test["current_value_eur"].values.astype(float),
             "Age-adjusted baseline": np.clip(age_baseline_predict(train, test), 0, None)}
    for name in ["HistGradientBoosting", "CatBoost"]:
        pipe = make_pipe(estimators()[name], num, CAT, True).fit(train[num + CAT], train[TARGET])
        preds[name] = np.clip(pipe.predict(test[num + CAT]), 0, None)
    return preds


TOP5 = {"GB1", "ES1", "IT1", "L1", "FR1"}


def e13(min_n=100):
    """Error breakdown of the 12-month benchmark (main split) by groups that are known at the reference date:
    age band, current-value band, league group (top-5 vs. other) and position. Groups are never defined by the
    future value. Reports n, RMSLE, MAE and direction accuracy per model, and the paired-bootstrap RMSLE difference
    of HistGradientBoosting against no change and against the age-adjusted baseline. Groups with < min_n rows are skipped."""
    df, train, test, cutoff = load_split(365)
    preds = _benchmark_predictions(train, test)
    cur = test["current_value_eur"].values.astype(float)
    groups = {
        "age band": pd.cut(test["age"], [0, 21, 26, 30, 100], right=False, labels=["<21", "21-25", "26-29", "30+"]),
        "current value": pd.cut(cur, [0, 1e6, 5e6, 20e6, np.inf], right=False, labels=["<1M", "1-5M", "5-20M", ">=20M"]),
        "league group": np.where(test["league"].isin(TOP5), "top-5 leagues", "other leagues"),
        "position": test["position"],
    }
    rows = []
    for gtype, lab in groups.items():
        lab = pd.Series(np.asarray(lab, dtype=object), index=test.index)
        for g in pd.unique(lab.dropna()):
            m = (lab == g).to_numpy()
            if m.sum() < min_n:
                continue
            y = test.loc[m, TARGET]
            ci = {"naive": boot_diff(y, preds["HistGradientBoosting"][m], preds["Naive (no change)"][m]),
                  "age": boot_diff(y, preds["HistGradientBoosting"][m], preds["Age-adjusted baseline"][m])}
            for name, p in preds.items():
                r = {"group_type": gtype, "group": g, "n": int(m.sum()), "model": name, **evaluate(y, p[m], cur[m])}
                if name == "HistGradientBoosting":
                    for tag, (d, lo, hi) in ci.items():
                        r.update({f"dRMSLE_vs_{tag}": d, f"dRMSLE_vs_{tag}_lo95": lo, f"dRMSLE_vs_{tag}_hi95": hi})
                rows.append(r)
    res = pd.DataFrame(rows); res.round(4).to_csv(OUT / "e13_subgroups.csv", index=False)
    piv = res.pivot_table(index=["group_type", "group", "n"], columns="model", values="RMSLE", sort=False)
    print(piv.round(3).to_string())


def e14():
    """Robustness to the sampling rule. The paper keeps the LAST valuation of each calendar year, which is only
    known once the year is over. Here the FIRST valuation of each year is used instead (known at the reference date).
    Same features, purged split, models and metrics as e2 at 12 months."""
    path = PROCESSED / "dataset_first.csv"
    if not path.exists():
        subprocess.run([sys.executable, str(SRC / "build_dataset.py")], check=True, cwd=str(ROOT),
                       env={**os.environ, "SAMPLING": "first", "HORIZON_DAYS": "365"})
    df = pd.read_csv(path, parse_dates=["date", "target_date"])
    train, test, cutoff = _split_frame(df)
    print(f"first-of-year sampling: {len(df):,} rows, train {len(train):,}, test {len(test):,}, cutoff {cutoff.date()}", flush=True)
    preds = _benchmark_predictions(train, test)
    cur = test["current_value_eur"].values.astype(float)
    rows = [{"sampling": "first valuation of year", "model": k, **evaluate(test[TARGET], p, cur), "n_train": len(train), "n_test": len(test)}
            for k, p in preds.items()]
    gb = rows[[r["model"] for r in rows].index("HistGradientBoosting")]
    for k, tag in [("Naive (no change)", "naive"), ("Age-adjusted baseline", "age")]:
        d, lo, hi = boot_diff(test[TARGET], preds["HistGradientBoosting"], preds[k])
        gb.update({f"dRMSLE_vs_{tag}": d, f"dRMSLE_vs_{tag}_lo95": lo, f"dRMSLE_vs_{tag}_hi95": hi})
    res = pd.DataFrame(rows); res.round(4).to_csv(OUT / "e14_first_of_year.csv", index=False)
    print(res[["model", "MAE_eur", "RMSLE", "direction_acc_pct"]].round(4).to_string(index=False))


if __name__ == "__main__":
    {"e10": e10, "e11": e11, "e13": e13, "e14": e14, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7}[sys.argv[1]]()
