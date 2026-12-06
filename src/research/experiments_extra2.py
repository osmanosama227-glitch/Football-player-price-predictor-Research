"""Extra experiments (part 2).  Usage:  python src/research/experiments_extra2.py e20|e21

e20: sampling sensitivity (target tolerance, minimum minutes, age range) + survivorship (who has no future valuation)
e21: sequence-model robustness check: GRU over the last 12 valuations + static features (JAX, CPU), vs. HistGB
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiments as X                                                   # noqa: E402
import build_dataset as B                                                 # noqa: E402
from experiments import (load_split, estimators, make_pipe, age_baseline_predict, boot_diff, boot_vs, OUT, CAT,   # noqa: E402
                         TARGET, FEATURE_SETS, PROCESSED, evaluate, rmsle)
from experiments_extra import momentum_predictions, fit_hgb, predict_hgb, growth_of    # noqa: E402

NUM = FEATURE_SETS["with_current_value"]
SEED = 42
CAND_FILE = PROCESSED / "candidates_tol365.csv"


# ------------------------------------------------------------------ candidate table (no filters)
def build_candidates():
    """Same construction as build_dataset.main (last valuation of each calendar year, point-in-time features) but WITHOUT the
    age / minutes / target filters, and with the nearest future valuation searched within +-365 days. The sensitivity runs then
    filter this table (a nearest valuation within +-T days is the same record whatever T >= its distance)."""
    if CAND_FILE.exists():
        return pd.read_csv(CAND_FILE, parse_dates=["date", "target_date", "target_key"])
    players = B._read("players", usecols=["player_id", "name", "position", "sub_position", "date_of_birth", "height_in_cm", "foot",
                                          "current_club_name", "current_club_domestic_competition_id"])
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    val_all = B._read("player_valuations", usecols=["player_id", "date", "market_value_in_eur", "player_club_domestic_competition_id"])
    val_all["date"] = pd.to_datetime(val_all["date"]).astype("datetime64[ns]")
    val_all = val_all.dropna(subset=["market_value_in_eur"])
    val_all = val_all[val_all["market_value_in_eur"] > 0].sort_values(["player_id", "date"]).reset_index(drop=True)
    g = val_all.groupby("player_id")
    val_all["prev_value"] = g["market_value_in_eur"].shift(1)
    val_all["prev2_value"] = g["market_value_in_eur"].shift(2)
    val_all["prev_date"] = g["date"].shift(1)
    val = val_all.copy()
    val["year"] = val["date"].dt.year
    val = (val.sort_values("date").drop_duplicates(["player_id", "year"], keep="last")
              .drop(columns=["prev_value", "prev2_value", "prev_date"]).reset_index(drop=True))
    val["row"] = val.index
    val["end_date"] = val["date"]
    app = B._read("appearances", usecols=["player_id", "date", "goals", "assists", "minutes_played"])
    app["date"] = pd.to_datetime(app["date"]).astype("datetime64[ns]")
    daily = (app.groupby(["player_id", "date"], as_index=False)
                .agg(goals=("goals", "sum"), assists=("assists", "sum"), minutes=("minutes_played", "sum"), apps=("date", "size"))
                .sort_values(["player_id", "date"]))
    for c in ["goals", "assists", "minutes", "apps"]:
        daily["cum_" + c] = daily.groupby("player_id")[c].cumsum()
    cum = daily[["player_id", "date"] + B.CUM].rename(columns={"date": "cum_date"})
    wf = B.window_features(val[["row", "player_id", "end_date"]], cum)
    df = val.set_index("row").join(wf).reset_index(drop=True)
    df = B.add_prev(df, "date", val_all).merge(players, on="player_id", how="left")
    df = df.rename(columns={"market_value_in_eur": "current_value_eur"})
    tgt = (val_all[["player_id", "date", "market_value_in_eur"]]
           .rename(columns={"date": "target_date", "market_value_in_eur": "future_value_eur"}).sort_values("target_date"))
    df["target_key"] = df["date"] + pd.Timedelta(days=365)
    df = pd.merge_asof(df.sort_values("target_key", kind="stable"), tgt, left_on="target_key", right_on="target_date", by="player_id",
                       direction="nearest", tolerance=pd.Timedelta(days=365))
    df["age"] = (df["date"] - df["date_of_birth"]).dt.days / 365.25
    df["offset_days"] = (df["target_date"] - df["target_key"]).abs().dt.days
    df = df[df["age"].notna()].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["goals_per90"] = np.where(df["minutes"] > 0, df["goals"] / df["minutes"] * 90, np.nan)
        df["assists_per90"] = np.where(df["minutes"] > 0, df["assists"] / df["minutes"] * 90, np.nan)
    df["log_current_value"] = np.log1p(df["current_value_eur"])
    df["value_trend"] = df["log_current_value"] - df["log_prev_value"]
    df["league"] = df["player_club_domestic_competition_id"].fillna("unknown")
    for c in ["position", "sub_position", "foot"]:
        df[c] = df[c].fillna("unknown")
    keep = ["player_id", "date", "target_date", "target_key", "offset_days", "age", "position", "sub_position", "league", "foot", "height_in_cm",
            "goals", "assists", "minutes", "apps", "goals_per90", "assists_per90", "career_goals", "career_minutes", "career_apps",
            "minutes_prev", "goals_prev", "current_value_eur", "log_current_value", "log_prev_value", "log_prev2_value",
            "days_since_prev", "value_trend", "future_value_eur"]
    df[keep].to_csv(CAND_FILE, index=False)
    print(f"candidates: {len(df):,} rows -> {CAND_FILE}", flush=True)
    return df[keep]


def select(cand, tol=120, min_minutes=180, age_lo=15, age_hi=45):
    m = (cand["offset_days"] <= tol) & cand["future_value_eur"].notna() & (cand["minutes"] >= min_minutes) & cand["age"].between(age_lo, age_hi)
    return cand[m].reset_index(drop=True)


def split(df):
    cutoff = df["date"].max() - pd.Timedelta(days=365)
    return df[df["target_date"] <= cutoff].reset_index(drop=True), df[df["date"] > cutoff].reset_index(drop=True), cutoff


# ------------------------------------------------------------------ e20
def e20():
    cand = build_candidates()
    base = select(cand)
    chk = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    same = len(base) == len(chk) and set(zip(base.player_id, base.date)) == set(zip(chk.player_id, chk.date))
    print(f"baseline rebuild: {len(base):,} rows (paper 66,192); same (player, date) set as dataset.csv: {same}", flush=True)

    # ---- survivorship: reference samples whose future window is fully observable, with / without a valuation near D + 365
    data_end = pd.read_csv(B.RAW / "player_valuations.csv.gz", usecols=["date"])["date"].max()
    data_end = pd.Timestamp(data_end)
    surv_rows = []
    for tol in (60, 120, 180):
        elig = cand[(cand["minutes"] >= 180) & cand["age"].between(15, 45) & (cand["target_key"] + pd.Timedelta(days=tol) <= data_end)]
        has = (elig["offset_days"] <= tol) & elig["future_value_eur"].notna()
        for name, sub in [("retained (has future valuation)", elig[has]), ("dropped out (none within window)", elig[~has])]:
            surv_rows.append({"tolerance_days": tol, "group": name, "n": len(sub), "share_pct": 100 * len(sub) / len(elig),
                              "median_current_value_eur": sub["current_value_eur"].median(), "median_age": sub["age"].median(),
                              "share_last_change_fall_pct": 100 * (sub["value_trend"] < 0).sum() / max(sub["value_trend"].notna().sum(), 1),
                              "share_under_1M_pct": 100 * (sub["current_value_eur"] < 1e6).mean(),
                              "share_age_30plus_pct": 100 * (sub["age"] >= 30).mean(),
                              "median_minutes": sub["minutes"].median()})
    sv = pd.DataFrame(surv_rows); sv.round(3).to_csv(OUT / "e20_survivorship.csv", index=False)
    print(sv.round(2).to_string(index=False), flush=True)

    # ---- sensitivity of the benchmark
    configs = [("baseline (tol 120, min 180 min, age 15-45)", dict())]
    configs += [(f"tolerance {t} days", dict(tol=t)) for t in (60, 180, 270)]
    configs += [(f"min minutes {m}", dict(min_minutes=m)) for m in (0, 90, 450, 900)]
    configs += [(f"age {a}-{b}", dict(age_lo=a, age_hi=b)) for a, b in ((16, 40), (18, 35))]
    rows = []
    for name, kw in configs:
        df = select(cand, **kw)
        tr, te, cutoff = split(df)
        cur = te["current_value_eur"].to_numpy(float)
        y = te[TARGET]
        p_gb = predict_hgb(fit_hgb(tr), te)
        p_age = np.clip(age_baseline_predict(tr, te), 0, None)
        mom = momentum_predictions(tr, te)
        p_mom = np.clip(mom["Momentum (repeat last change)"], 0, None)
        d_n = boot_diff(y, p_gb, cur)
        d_a = boot_diff(y, p_gb, p_age)
        r = {"config": name, "n_all": len(df), "n_train": len(tr), "n_test": len(te), "cutoff": cutoff.date(),
             "RMSLE_naive": rmsle(y, cur), "RMSLE_age": rmsle(y, p_age), "RMSLE_momentum": rmsle(y, p_mom), "RMSLE_HistGB": rmsle(y, p_gb),
             "dRMSLE_vs_naive": d_n[0], "vs_naive_lo95": d_n[1], "vs_naive_hi95": d_n[2],
             "dRMSLE_vs_age": d_a[0], "vs_age_lo95": d_a[1], "vs_age_hi95": d_a[2],
             "dir_acc_HistGB": evaluate(y, p_gb, cur)["direction_acc_pct"], "dir_acc_always_fall": 100 * float((y[y != cur] < cur[y != cur]).mean())}
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        pd.DataFrame(rows).round(4).to_csv(OUT / "e20_sampling_sensitivity.csv", index=False)


# ------------------------------------------------------------------ e21 : GRU
def _sequences(df, K=12):
    val = B._read("player_valuations", usecols=["player_id", "date", "market_value_in_eur"])
    val["date"] = pd.to_datetime(val["date"]).astype("datetime64[ns]")
    val = val.dropna(subset=["market_value_in_eur"])
    val = val[val["market_value_in_eur"] > 0].drop_duplicates(["player_id", "date"], keep="last").sort_values(["player_id", "date"]).reset_index(drop=True)
    pid = val["player_id"].to_numpy()
    d64 = val["date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    lv = np.log1p(val["market_value_in_eur"].to_numpy(float))
    key = pd.MultiIndex.from_arrays([val["player_id"], val["date"]])
    pos = key.get_indexer(pd.MultiIndex.from_arrays([df["player_id"], df["date"]]))
    assert (pos >= 0).all(), "sample valuation not found"
    N = len(df)
    seq = np.zeros((N, K, 3), dtype=np.float32)
    for k in range(K):                                 # k = 0 is the current valuation, k = 1 the one before, ...
        j = pos - k
        ok = (j >= 0) & (pid[np.clip(j, 0, None)] == df["player_id"].to_numpy())
        jj = np.clip(j, 0, None)
        slot = K - 1 - k
        seq[:, slot, 0] = np.where(ok, lv[jj] - lv[pos], 0)
        seq[:, slot, 1] = np.where(ok, (d64[pos] - d64[jj]) / 365.0, 0)
        seq[:, slot, 2] = ok
    return seq[:, :, :2], seq[:, :, 2]


def _static_matrix(train, others):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CAT)])
    A = pre.fit_transform(train[NUM + CAT]).astype(np.float32)
    return A, [pre.transform(o[NUM + CAT]).astype(np.float32) for o in others]


def e21(K=12, H=32, seeds=(0, 1, 2)):
    import jax, jax.numpy as jnp, optax
    df, train, test, cutoff = load_split(365)
    cur_te = test["current_value_eur"].to_numpy(float)
    y_te = test[TARGET]
    g_tr = growth_of(train[TARGET], train["current_value_eur"]).astype(np.float32)
    S_tr, (S_te,) = _static_matrix(train, [test])
    Q_tr, M_tr = _sequences(train, K); Q_te, M_te = _sequences(test, K)
    print("static dim", S_tr.shape[1], "sequence", Q_tr.shape, flush=True)
    q85 = train["date"].quantile(0.85)
    i_fit = np.where(train["target_date"] <= q85)[0]                       # purged validation: labels known at q85
    i_val = np.where(train["date"] > q85)[0]

    def glorot(k, shape):
        lim = np.sqrt(6 / (shape[0] + shape[1])); return jax.random.uniform(k, shape, minval=-lim, maxval=lim)

    def init(key, S, use_seq):
        ks = jax.random.split(key, 8)
        p = {"s1": glorot(ks[0], (S, 64)), "sb1": jnp.zeros(64), "s2": glorot(ks[1], (64, 32)), "sb2": jnp.zeros(32),
             "h1": glorot(ks[2], (32 + (H if use_seq else 0), 64)), "hb1": jnp.zeros(64), "h2": glorot(ks[3], (64, 1)), "hb2": jnp.zeros(1)}
        if use_seq:
            p.update({"Wi": glorot(ks[4], (2, 3 * H)), "Wh": glorot(ks[5], (H, 3 * H)), "bg": jnp.zeros(3 * H)})
        return p

    def gru(p, xs, mask):
        def step(h, inp):
            x, m = inp
            gi = x @ p["Wi"] + p["bg"]; gh = h @ p["Wh"]
            ir, iz, i_n = jnp.split(gi, 3, -1); hr, hz, hn = jnp.split(gh, 3, -1)
            r = jax.nn.sigmoid(ir + hr); z = jax.nn.sigmoid(iz + hz); n = jnp.tanh(i_n + r * hn)
            h_new = (1 - z) * n + z * h
            return m[:, None] * h_new + (1 - m[:, None]) * h, None
        h, _ = jax.lax.scan(step, jnp.zeros((xs.shape[0], H)), (jnp.swapaxes(xs, 0, 1), mask.T))
        return h

    def make_fns(use_seq):
        def forward(p, xs, mk, st):
            s = jax.nn.relu(jax.nn.relu(st @ p["s1"] + p["sb1"]) @ p["s2"] + p["sb2"])
            z = jnp.concatenate([gru(p, xs, mk), s], -1) if use_seq else s
            return (jax.nn.relu(z @ p["h1"] + p["hb1"]) @ p["h2"] + p["hb2"])[:, 0]
        def loss(p, xs, mk, st, g):
            return jnp.mean((forward(p, xs, mk, st) - g) ** 2)
        opt = optax.adamw(1e-3, weight_decay=1e-4)
        @jax.jit
        def step(p, o, xs, mk, st, g):
            l, gr = jax.value_and_grad(loss)(p, xs, mk, st, g)
            up, o = opt.update(gr, o, p); return optax.apply_updates(p, up), o, l
        fwd = jax.jit(forward)
        return opt, step, fwd

    def predict(fwd, p, Q, M, S, bs=4096):
        out = [np.asarray(fwd(p, Q[i:i + bs], M[i:i + bs], S[i:i + bs])) for i in range(0, len(S), bs)]
        return np.concatenate(out)

    def fit(use_seq, seed, idx_tr, idx_ev=None, max_epochs=40, patience=6, fixed_epochs=None, bs=256):
        opt, step, fwd = make_fns(use_seq)
        p = init(jax.random.PRNGKey(seed), S_tr.shape[1], use_seq); o = opt.init(p)
        rng = np.random.default_rng(seed)
        best, best_ep, bad, hist = np.inf, 0, 0, []
        n_ep = fixed_epochs or max_epochs
        for ep in range(1, n_ep + 1):
            perm = rng.permutation(idx_tr)
            for i in range(0, len(perm), bs):
                b = perm[i:i + bs]
                p, o, _ = step(p, o, Q_tr[b], M_tr[b], S_tr[b], g_tr[b])
            if idx_ev is not None:
                v = float(np.sqrt(np.mean((predict(fwd, p, Q_tr[idx_ev], M_tr[idx_ev], S_tr[idx_ev]) - g_tr[idx_ev]) ** 2)))
                hist.append(v)
                if v < best - 1e-5:
                    best, best_ep, bad = v, ep, 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
        return p, fwd, best_ep, hist

    results, test_preds = [], {}
    for use_seq, label in [(True, "GRU (12 valuations) + static"), (False, "MLP (static only)")]:
        per_seed, g_list = [], []
        for sd in seeds:
            _, _, ep, hist = fit(use_seq, sd, i_fit, i_val)
            p, fwd, _, _ = fit(use_seq, sd, np.arange(len(train)), None, fixed_epochs=ep)
            g_pred = predict(fwd, p, Q_te, M_te, S_te)
            g_list.append(g_pred)
            pr = np.clip(np.expm1(np.log1p(cur_te) + g_pred), 0, None)
            per_seed.append(rmsle(y_te, pr))
            print(label, "seed", sd, "best epoch", ep, "val RMSLE(log growth)", round(min(hist), 4), "test RMSLE", round(per_seed[-1], 4), flush=True)
        g_ens = np.mean(g_list, axis=0)
        pr_ens = np.clip(np.expm1(np.log1p(cur_te) + g_ens), 0, None)
        test_preds[label] = pr_ens
        results.append({"model": label, "RMSLE_seed_mean": np.mean(per_seed), "RMSLE_seed_sd": np.std(per_seed, ddof=1),
                        **{f"ens_{k}": v for k, v in evaluate(y_te, pr_ens, cur_te).items()}})
    p_gb = predict_hgb(fit_hgb(train), test)
    p_age = np.clip(age_baseline_predict(train, test), 0, None)
    test_preds["HistGradientBoosting"] = p_gb
    for name, p in [("HistGradientBoosting", p_gb), ("Age-adjusted baseline", p_age), ("Naive (no change)", cur_te)]:
        results.append({"model": name, **{f"ens_{k}": v for k, v in evaluate(y_te, p, cur_te).items()}})
    res = pd.DataFrame(results); res.round(4).to_csv(OUT / "e21_sequence_model.csv", index=False)
    print(res.round(4).to_string(index=False), flush=True)
    comp = []
    for a, b in [("GRU (12 valuations) + static", "HistGradientBoosting"), ("GRU (12 valuations) + static", "MLP (static only)"),
                 ("MLP (static only)", "HistGradientBoosting"), ("GRU (12 valuations) + static", "Age-adjusted baseline")]:
        pa = test_preds[a]
        pb = test_preds[b] if b in test_preds else p_age
        comp.append({"a": a, "b": b, **boot_vs(y_te, cur_te, pa, pb)})
    pd.DataFrame(comp).to_csv(OUT / "e21_bootstrap.csv", index=False)
    print(pd.DataFrame(comp)[["a", "b", "d_RMSLE_mean", "d_RMSLE_lo95", "d_RMSLE_hi95", "d_MAE_mean", "d_dir_acc_pct_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    {"e20": e20, "e21": e21}[sys.argv[1]]()
