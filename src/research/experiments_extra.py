"""Extra experiments added for the revised paper.  Usage:  python src/research/experiments_extra.py e16|e17|e18|e19

e16: independence of the 12-month test set (player-level bootstrap) and share of falls by target year (COVID check)
e17: momentum baselines ("repeat the last valuation change", damped, age + damped momentum) at 6/12/24 months and per year
e18: prediction intervals (split conformal, conformalized quantile regression, Mondrian by age band) + subgroup coverage
e19: decision metrics: rank correlation of predicted vs. actual growth and precision in the top decile (all / under-23)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as X                                                   # noqa: E402
from experiments import (load_split, estimators, make_pipe, age_baseline_predict, boot_vs, TOP5, OUT,   # noqa: E402
                         CAT, TARGET, FEATURE_SETS, PROCESSED, evaluate)
from scipy.stats import spearmanr                                         # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor                # noqa: E402

NUM = FEATURE_SETS["with_current_value"]
SEED = 42


def rmsle(y, p):
    return X.rmsle(y, p)


def fit_hgb(train):
    return make_pipe(estimators()["HistGradientBoosting"], NUM, CAT, True).fit(train[NUM + CAT], train[TARGET])


def predict_hgb(pipe, test):
    return np.clip(pipe.predict(test[NUM + CAT]), 0, None)


def growth_of(y, cur):
    return np.log1p(np.asarray(y, float)) - np.log1p(np.asarray(cur, float))


def momentum_predictions(train, test):
    """Return dict name -> euro forecast for the three momentum-type baselines (fitted only on `train`)."""
    cur = test["current_value_eur"].to_numpy(float)
    lc = np.log1p(cur)
    t_tr = train["value_trend"].fillna(0).to_numpy(float)
    t_te = test["value_trend"].fillna(0).to_numpy(float)
    g_tr = growth_of(train[TARGET], train["current_value_eur"])
    out = {"Momentum (repeat last change)": np.expm1(lc + t_te)}
    beta = float((g_tr * t_tr).sum() / (t_tr ** 2).sum())                      # damped momentum, through the origin
    out["Damped momentum"] = np.expm1(lc + beta * t_te)
    age_tr = growth_of(age_baseline_predict(train, train), train["current_value_eur"])
    age_te = growth_of(age_baseline_predict(train, test), cur)
    r_tr = g_tr - age_tr
    beta2 = float((r_tr * t_tr).sum() / (t_tr ** 2).sum())
    out["Age + damped momentum"] = np.expm1(lc + age_te + beta2 * t_te)
    out["_betas"] = (beta, beta2)
    return out


# ------------------------------------------------------------------ e16
def e16():
    df, train, test, cutoff = load_split(365)
    cur = test["current_value_eur"].to_numpy(float)
    y = test[TARGET].to_numpy(float)
    print(f"test rows {len(test):,}, distinct players {test['player_id'].nunique():,}")
    pipe = fit_hgb(train)
    p_gb = predict_hgb(pipe, test)
    p_age = np.clip(age_baseline_predict(train, test), 0, None)
    # player-level (cluster) bootstrap
    codes, uniq = pd.factorize(test["player_id"])
    members = [np.where(codes == k)[0] for k in range(len(uniq))]
    rng = np.random.default_rng(0)
    d_naive, d_age, m_naive, m_age = [], [], [], []
    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    for _ in range(1000):
        pick = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([members[k] for k in pick])
        d_naive.append(rmsle(y[i], p_gb[i]) - rmsle(y[i], cur[i]))
        d_age.append(rmsle(y[i], p_gb[i]) - rmsle(y[i], p_age[i]))
        m_naive.append(mae(y[i], p_gb[i]) - mae(y[i], cur[i]))
        m_age.append(mae(y[i], p_gb[i]) - mae(y[i], p_age[i]))
    rows = [{"comparison": "HistGB minus no change", "n_rows": len(test), "n_players": len(uniq),
             "dRMSLE": rmsle(y, p_gb) - rmsle(y, cur), "lo95": np.percentile(d_naive, 2.5), "hi95": np.percentile(d_naive, 97.5),
             "dMAE_eur": mae(y, p_gb) - mae(y, cur), "dMAE_lo95": np.percentile(m_naive, 2.5), "dMAE_hi95": np.percentile(m_naive, 97.5)},
            {"comparison": "HistGB minus age baseline", "n_rows": len(test), "n_players": len(uniq),
             "dRMSLE": rmsle(y, p_gb) - rmsle(y, p_age), "lo95": np.percentile(d_age, 2.5), "hi95": np.percentile(d_age, 97.5),
             "dMAE_eur": mae(y, p_gb) - mae(y, p_age), "dMAE_lo95": np.percentile(m_age, 2.5), "dMAE_hi95": np.percentile(m_age, 97.5)}]
    pd.DataFrame(rows).round(4).to_csv(OUT / "e16_player_bootstrap.csv", index=False)  # dMAE columns added Dec 2026
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    # share of falls among changed valuations, by target year (whole 12-month dataset)
    d = df[df[TARGET] != df["current_value_eur"]].copy()
    d["target_year"] = d["target_date"].dt.year
    g = d.groupby("target_year").apply(lambda s: pd.Series({"n_changed": len(s), "share_fell_pct": 100 * (s[TARGET] < s["current_value_eur"]).mean()}),
                                       include_groups=False).reset_index()
    g.round(2).to_csv(OUT / "e16_falls_by_target_year.csv", index=False)
    print(g.round(2).to_string(index=False))
    others = g[g.target_year != 2020]
    print("2020:", g.loc[g.target_year == 2020, "share_fell_pct"].iloc[0].round(1),
          "other years range:", others.share_fell_pct.min().round(1), "-", others.share_fell_pct.max().round(1))


# ------------------------------------------------------------------ e17
def e17():
    rows = []
    for h in (182, 365, 730):
        df, train, test, cutoff = load_split(h)
        cur = test["current_value_eur"].to_numpy(float)
        y = test[TARGET]
        p_gb = predict_hgb(fit_hgb(train), test)
        p_age = np.clip(age_baseline_predict(train, test), 0, None)
        mom = momentum_predictions(train, test)
        betas = mom.pop("_betas")
        preds = {"Naive (no change)": cur, "Age-adjusted baseline": p_age, **{k: np.clip(v, 0, None) for k, v in mom.items()},
                 "HistGradientBoosting": p_gb}
        for k, p in preds.items():
            rows.append({"horizon_days": h, "model": k, **evaluate(y, p, cur), "n_test": len(test),
                         "beta": betas[0] if k == "Damped momentum" else (betas[1] if k == "Age + damped momentum" else np.nan)})
        print(h, {k: round(rmsle(y, p), 4) for k, p in preds.items()}, "betas", betas, flush=True)
        if h == 365:
            comp = []
            for a, b in [("Momentum (repeat last change)", "Naive (no change)"), ("Damped momentum", "Naive (no change)"),
                         ("Age + damped momentum", "Age-adjusted baseline"), ("HistGradientBoosting", "Momentum (repeat last change)"),
                         ("HistGradientBoosting", "Damped momentum"), ("HistGradientBoosting", "Age + damped momentum")]:
                comp.append({"a": a, "b": b, **boot_vs(y, cur, preds[a], preds[b])})
            pd.DataFrame(comp).to_csv(OUT / "e17_bootstrap_12m.csv", index=False)
            print(pd.DataFrame(comp)[["a", "b", "d_RMSLE_mean", "d_RMSLE_lo95", "d_RMSLE_hi95", "d_MAE_mean", "d_dir_acc_pct_mean"]].round(4).to_string(index=False))
    pd.DataFrame(rows).round(4).to_csv(OUT / "e17_momentum_horizons.csv", index=False)
    # rolling years (12 months)
    df = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    ry = []
    for Y in range(2017, 2025):
        a, b = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr, te = df[df.target_date <= a], df[(df.date >= a) & (df.date < b)]
        cur = te["current_value_eur"].to_numpy(float)
        mom = momentum_predictions(tr, te); mom.pop("_betas")
        preds = {"Naive (no change)": cur, "Age-adjusted baseline": np.clip(age_baseline_predict(tr, te), 0, None),
                 **{k: np.clip(v, 0, None) for k, v in mom.items()}, "HistGradientBoosting": predict_hgb(fit_hgb(tr), te)}
        for k, p in preds.items():
            ry.append({"test_year": Y, "model": k, **evaluate(te[TARGET], p, cur), "n_test": len(te)})
        print("year", Y, {k: round(rmsle(te[TARGET], p), 3) for k, p in preds.items()}, flush=True)
    ry = pd.DataFrame(ry); ry.round(4).to_csv(OUT / "e17_momentum_rolling.csv", index=False)
    piv = ry.pivot(index="test_year", columns="model", values="RMSLE")
    summ = pd.DataFrame({"RMSLE_mean": piv.mean(), "years_beating_naive": (piv.lt(piv["Naive (no change)"], axis=0)).sum(),
                         "years_beating_age": (piv.lt(piv["Age-adjusted baseline"], axis=0)).sum(),
                         "years_gb_beats_it": (piv["HistGradientBoosting"].values[:, None] < piv.values).sum(axis=0)})
    summ.round(4).to_csv(OUT / "e17_momentum_rolling_summary.csv"); print(summ.round(4))


# ------------------------------------------------------------------ e18
def _group_frames(test):
    cur = test["current_value_eur"].to_numpy(float)
    return {
        "age band": pd.cut(test["age"], [0, 21, 26, 30, 100], right=False, labels=["<21", "21-25", "26-29", "30+"]),
        "current value": pd.cut(cur, [0, 1e6, 5e6, 20e6, np.inf], right=False, labels=["<1M", "1-5M", "5-20M", ">=20M"]),
        "league group": pd.Series(np.where(test["league"].isin(TOP5), "top-5 leagues", "other leagues"), index=test.index),
        "position": test["position"],
    }


def _conf_q(scores, alpha):
    n = len(scores)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(scores)[k - 1])


def e18(alpha=0.10):
    df, train, test, cutoff = load_split(365)
    q80 = train["date"].quantile(0.8)
    fit = train[train["target_date"] <= q80].reset_index(drop=True)                 # purged: labels known at q80
    cal = train[(train["date"] > q80)].reset_index(drop=True)                      # labels known at the main cutoff
    print(f"fit {len(fit):,}  calibration {len(cal):,}  test {len(test):,}  alpha={alpha}", flush=True)
    cur_te = test["current_value_eur"].to_numpy(float)
    g_te = growth_of(test[TARGET], cur_te)
    g_cal = growth_of(cal[TARGET], cal["current_value_eur"])

    mean_pipe = make_pipe(estimators()["HistGradientBoosting"], NUM, CAT, True).fit(fit[NUM + CAT], fit[TARGET])
    m_cal, m_te = mean_pipe.estimator_.predict(cal[NUM + CAT]), mean_pipe.estimator_.predict(test[NUM + CAT])
    print("point forecast of the fit-set model, test RMSLE:", round(rmsle(test[TARGET], np.clip(np.expm1(np.log1p(cur_te) + m_te), 0, None)), 4), flush=True)

    def qpipe(q):
        est = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05, l2_regularization=1.0, random_state=SEED)
        return make_pipe(est, NUM, CAT, True).fit(fit[NUM + CAT], fit[TARGET]).estimator_
    lo_m, hi_m = qpipe(alpha / 2), qpipe(1 - alpha / 2)
    lo_cal, hi_cal = lo_m.predict(cal[NUM + CAT]), hi_m.predict(cal[NUM + CAT])
    lo_te, hi_te = lo_m.predict(test[NUM + CAT]), hi_m.predict(test[NUM + CAT])

    intervals = {}
    q = _conf_q(np.abs(g_cal - m_cal), alpha)
    intervals["Split conformal (HistGB mean)"] = (m_te - q, m_te + q)
    s = np.maximum(lo_cal - g_cal, g_cal - hi_cal); qc = _conf_q(s, alpha)
    intervals["CQR (HistGB quantiles)"] = (lo_te - qc, hi_te + qc)
    intervals["Raw quantile regression (no calibration)"] = (lo_te, hi_te)
    # Mondrian conformal by age band (separate calibration per band)
    bands_cal = pd.cut(cal["age"], [0, 21, 26, 30, 100], right=False, labels=["<21", "21-25", "26-29", "30+"])
    bands_te = pd.cut(test["age"], [0, 21, 26, 30, 100], right=False, labels=["<21", "21-25", "26-29", "30+"])
    lo_mo, hi_mo = np.zeros(len(test)), np.zeros(len(test))
    for b in bands_te.cat.categories:
        mc, mt = (bands_cal == b).to_numpy(), (bands_te == b).to_numpy()
        qb = _conf_q(np.abs(g_cal[mc] - m_cal[mc]), alpha)
        lo_mo[mt], hi_mo[mt] = m_te[mt] - qb, m_te[mt] + qb
    intervals["Mondrian conformal by age band"] = (lo_mo, hi_mo)
    # reference: conformal interval around "no change" (growth 0)
    qn = _conf_q(np.abs(g_cal), alpha)
    intervals["Conformal around no change"] = (np.full(len(test), -qn), np.full(len(test), qn))

    groups = _group_frames(test)
    over, sub = [], []
    for name, (lo, hi) in intervals.items():
        cov = (g_te >= lo) & (g_te <= hi)
        width = hi - lo
        over.append({"method": name, "nominal": 1 - alpha, "coverage": cov.mean(), "mean_width_log": width.mean(),
                     "median_width_ratio_upper_over_lower": float(np.median(np.exp(width))),
                     "n_test": len(test)})
        for gt, lab in groups.items():
            lab = pd.Series(np.asarray(lab, dtype=object), index=test.index)
            for gname in pd.unique(lab.dropna()):
                m = (lab == gname).to_numpy()
                if m.sum() < 100:
                    continue
                sub.append({"method": name, "group_type": gt, "group": gname, "n": int(m.sum()),
                            "coverage": cov[m].mean(), "mean_width_log": width[m].mean()})
    ov, sb = pd.DataFrame(over), pd.DataFrame(sub)
    ov.round(4).to_csv(OUT / "e18_intervals_overall.csv", index=False)
    sb.round(4).to_csv(OUT / "e18_intervals_subgroups.csv", index=False)
    print(ov.round(4).to_string(index=False))
    for nm in ["Split conformal (HistGB mean)", "CQR (HistGB quantiles)", "Mondrian conformal by age band"]:
        t = sb[sb.method == nm]
        print(nm, "subgroup coverage min/max:", t.coverage.min().round(3), t.coverage.max().round(3))
    print(sb[sb.method == "Split conformal (HistGB mean)"].round(3).to_string(index=False))
    print(sb[sb.method == "CQR (HistGB quantiles)"].round(3).to_string(index=False))


# ------------------------------------------------------------------ e19
def _decision_stats(g_true, pred, top=0.10):
    """Spearman, precision@top and realised growth of the top-`top` predicted."""
    n = len(g_true)
    k = max(int(round(n * top)), 1)
    order = np.argsort(-pred, kind="stable")[:k]
    thr = np.sort(g_true)[::-1][k - 1]
    actual_top = g_true >= thr
    prec = actual_top[order].mean()
    return {"spearman": spearmanr(pred, g_true)[0], "precision_top": prec, "lift": prec / top,
            "mean_growth_top": g_true[order].mean(), "mean_growth_all": g_true.mean(),
            "share_rose_top": (g_true[order] > 0).mean()}


def e19(top=0.10):
    df, train, test, cutoff = load_split(365)
    cur = test["current_value_eur"].to_numpy(float)
    g = growth_of(test[TARGET], cur)
    p_gb = predict_hgb(fit_hgb(train), test)
    p_age = np.clip(age_baseline_predict(train, test), 0, None)
    mom = momentum_predictions(train, test); mom.pop("_betas")
    rng = np.random.default_rng(0)
    noise = 1e-9 * rng.standard_normal(len(test))                                  # breaks ties (age baseline is a step function)
    preds = {"HistGradientBoosting": growth_of(p_gb, cur), "Age-adjusted baseline": growth_of(p_age, cur),
             "Momentum (repeat last change)": growth_of(np.clip(mom["Momentum (repeat last change)"], 0, None), cur),
             "Age + damped momentum": growth_of(np.clip(mom["Age + damped momentum"], 0, None), cur),
             "Random ranking": rng.standard_normal(len(test))}
    subsets = {"all players": np.ones(len(test), bool), "under 23": (test["age"] < 23).to_numpy(),
               "under 23, value >= 1M": ((test["age"] < 23) & (test["current_value_eur"] >= 1e6)).to_numpy()}
    rows = []
    for sname, mask in subsets.items():
        idx = np.where(mask)[0]
        print(sname, len(idx), flush=True)
        boot_idx = [rng.integers(0, len(idx), len(idx)) for _ in range(1000)]
        for name, p in preds.items():
            pp = p[idx] + noise[idx]
            base = _decision_stats(g[idx], pp, top)
            bs = [_decision_stats(g[idx][b], pp[b], top) for b in boot_idx]
            r = {"subset": sname, "n": len(idx), "model": name}
            for k_, v in base.items():
                r[k_] = v
                if k_ in ("spearman", "precision_top", "lift", "mean_growth_top"):
                    arr = np.array([b[k_] for b in bs])
                    r[k_ + "_lo95"], r[k_ + "_hi95"] = np.percentile(arr, 2.5), np.percentile(arr, 97.5)
            rows.append(r)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / "e19_decision_metrics.csv", index=False)
    print(res[["subset", "model", "n", "spearman", "spearman_lo95", "spearman_hi95", "precision_top", "precision_top_lo95",
               "precision_top_hi95", "lift", "mean_growth_top", "mean_growth_all", "share_rose_top"]].round(3).to_string(index=False))
    # paired bootstrap: HistGB minus age baseline
    comp = []
    for sname, mask in subsets.items():
        idx = np.where(mask)[0]
        d_sp, d_pr = [], []
        for _ in range(1000):
            b = rng.integers(0, len(idx), len(idx))
            a1 = _decision_stats(g[idx][b], preds["HistGradientBoosting"][idx][b] + noise[idx][b], top)
            a2 = _decision_stats(g[idx][b], preds["Age-adjusted baseline"][idx][b] + noise[idx][b], top)
            d_sp.append(a1["spearman"] - a2["spearman"]); d_pr.append(a1["precision_top"] - a2["precision_top"])
        comp.append({"subset": sname, "n": len(idx), "dSpearman_gb_minus_age": np.mean(d_sp), "lo95": np.percentile(d_sp, 2.5), "hi95": np.percentile(d_sp, 97.5),
                     "dPrecision_gb_minus_age": np.mean(d_pr), "p_lo95": np.percentile(d_pr, 2.5), "p_hi95": np.percentile(d_pr, 97.5)})
    pd.DataFrame(comp).round(4).to_csv(OUT / "e19_decision_gb_vs_age.csv", index=False)
    print(pd.DataFrame(comp).round(4).to_string(index=False))


if __name__ == "__main__":
    {"e16": e16, "e17": e17, "e18": e18, "e19": e19}[sys.argv[1]]()
