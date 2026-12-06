"""SHAP Player Explorer — pick ANY player (or compare 2-4 players), see why the model forecasts them.

Run on the laptop, from the football2 folder:
    streamlit run src/shap_explorer.py

How it works:
  * Player picker: every player in dataset.csv (12-month forecast table,
    66,192 rows). Type a name to search, then pick a reference date
    if the player has several years. Every row has a known future
    value, so predicted vs actual is shown next to the explanation.
  * Model: the same XGBoost 12-month forecaster as e6/e6b, trained once
    on the purged temporal train split and cached. No saved model file
    is needed (models/best_model.joblib is not on the laptop).
  * SHAP: TreeExplainer on that model, grouped back to the original
    features (same grouping as e6). The waterfall title is kept short
    on purpose — the numbers live in the metrics and table below it,
    so nothing is cut off.

What SHAP means here, in plain words: the model forecasts the CHANGE
in value, log(future / current). Each bar is how much one feature
pushes that change up (red) or down (blue). Age is usually the biggest
push. This explains one forecast, it does not prove the feature caused
the change, and it is not a transfer fee.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "research"))

from config import RAW, PROCESSED, league_name  # noqa: E402
from train import FEATURE_SETS, CAT, TARGET  # noqa: E402
from experiments import load_split, estimators, make_pipe, _group_of  # noqa: E402

st.set_page_config(page_title="SHAP Player Explorer", page_icon="🔍")
st.title("🔍 SHAP Player Explorer")
st.caption("Pick any player, or compare several side by side. See the 12-month forecast — and why the model made it.")


@st.cache_data
def load_dataset():
    df = pd.read_csv(PROCESSED / "dataset.csv", parse_dates=["date", "target_date"])
    names = pd.read_csv(RAW / "players.csv.gz", usecols=["player_id", "name"])
    df = df.merge(names, on="player_id", how="left")
    return df


@st.cache_resource
def load_model():
    _, train, _, _ = load_split(365)
    num = FEATURE_SETS["with_current_value"]
    pipe = make_pipe(estimators()["XGBoost"], num, CAT, True).fit(
        train[num + CAT], train[TARGET])
    inner = pipe.estimator_
    return pipe, inner.named_steps["pre"], inner.named_steps["model"]


def pick_row(label, choice, key):
    """Reference-date picker for one chosen player; returns a one-row frame."""
    rows = df[df["player_id"] == labels[choice]].sort_values("date")
    if len(rows) == 1:
        return rows.iloc[[0]]
    d = st.selectbox(f"Reference date for {label}", [str(x.date()) for x in rows["date"]],
                     index=len(rows) - 1, key=key)
    return rows[rows["date"].astype(str).str.startswith(d)].iloc[[0]]


def explain(rows):
    """SHAP (grouped by original feature) + forecast for a frame of rows."""
    import shap
    pipe, pre, mdl = load_model()
    num = FEATURE_SETS["with_current_value"]
    ex = shap.TreeExplainer(mdl)
    sv = ex.shap_values(pre.transform(rows[num + CAT]))
    groups = [_group_of(n, CAT) for n in pre.get_feature_names_out()]
    G = pd.DataFrame(sv, columns=groups).T.groupby(level=0).sum().T
    base = float(np.ravel(ex.expected_value)[0])
    pred = np.clip(pipe.predict(rows[num + CAT]), 0, None)
    return G, base, pred


def metrics(r, pred):
    cur, actual = float(r["current_value_eur"]), float(r[TARGET])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current value", f"€{cur/1e6:,.2f}M")
    c2.metric("Predicted in 12 months", f"€{pred/1e6:,.2f}M", delta=f"{(pred/cur-1)*100:+.0f}% vs today")
    c3.metric("Actual value", f"€{actual/1e6:,.2f}M")
    c4.metric("Model error", f"{(pred-actual)/actual*100:+.1f}%")


def detail_table(r, g, row, feats):
    return pd.DataFrame([{
        "Feature": f, "Player's value": str(r[f]) if f in row.columns else "",
        "SHAP (log ratio)": round(float(g[f]), 3),
        "Pushes": "up 📈" if g[f] > 0 else "down 📉"} for f in feats])


df = load_dataset()
st.write(f"{df['player_id'].nunique():,} players, {len(df):,} forecast rows"
         " (one row per player per year).")

players = (df[["player_id", "name"]].drop_duplicates().sort_values("name"))
labels = {f"{r['name']}  (id {int(r['player_id'])})": int(r["player_id"])
          for _, r in players.iterrows()}

mode = st.radio("Mode", ["Single player", "Compare players"], horizontal=True)

# ------------------------------------------------------------------ single player
if mode == "Single player":
    choice = st.selectbox("Choose a player (type to search)", list(labels.keys()), index=None,
                          placeholder="Type a name, e.g. Bukayo Saka")
    if choice is None:
        st.info("Pick a player above to see their SHAP explanation.")
        st.stop()
    row = pick_row(choice.split("  (id")[0], choice, "date_single")
    r = row.iloc[0]
    with st.spinner("Training the XGBoost forecaster once and explaining this player…"):
        import shap
        import matplotlib.pyplot as plt
        G, base_value, pred = explain(row)
        feats = list(G.abs().mean().sort_values(ascending=False).index[:10])
    st.subheader(f"{r['name']} — age {r['age']:.0f}, {r['position']} / "
                 f"{league_name(r['league'])}, reference {r['date'].date()}")
    metrics(r, float(pred[0]))
    st.subheader("Why? — SHAP waterfall (top 10 features)")
    e = shap.Explanation(values=G.iloc[0][feats].values, base_values=base_value,
                         data=[str(r[f]) if f in row.columns else "" for f in feats],
                         feature_names=feats)
    fig = plt.figure(figsize=(10, 5))
    shap.plots.waterfall(e, show=False)
    plt.title(f"{r['name']}  |  age {r['age']:.0f}", fontsize=12)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption("Red pushes the forecast up, blue pushes it down, in log-ratio units. The full"
               " numbers are in the table below — the title is kept short so it is never cut off.")
    detail = detail_table(r, G.iloc[0], row, feats)
    st.dataframe(detail, use_container_width=True)
    st.download_button("Download this player's SHAP table (CSV)", detail.to_csv(index=False),
                       "shap_player.csv", "text/csv")

# ------------------------------------------------------------------ compare players
else:
    chosen = st.multiselect("Choose 2 to 4 players (type to search)", list(labels.keys()),
                            max_selections=4, placeholder="e.g. Lamine Yamal, Luka Modrić")
    if len(chosen) < 2:
        st.info("Pick at least two players to compare them.")
        st.stop()
    rows = pd.concat([pick_row(c.split("  (id")[0], c, f"date_cmp_{i}")
                      for i, c in enumerate(chosen)], ignore_index=True)
    top = st.slider("Features shown per player", 5, 12, 8)
    with st.spinner("Training the XGBoost forecaster once and explaining these players…"):
        import matplotlib.pyplot as plt
        G, base_value, pred = explain(rows)
    n = len(rows)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.6), sharex=True)
    axes = np.atleast_1d(axes)
    lim, out = 0.0, []
    for i, ax in enumerate(axes):
        r, g = rows.iloc[i], G.iloc[i]
        feats = list(g.abs().sort_values(ascending=False).index[:top])
        vals = [float(g[f]) for f in feats] + [float(g.drop(feats).sum())]
        labs = [f"{f} = {r[f]:.3g}" if f in rows.columns and isinstance(r[f], (int, float, np.number))
                else f"{f} = {r[f]}" if f in rows.columns else f for f in feats] + ["other features"]
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, color=["#c0392b" if v > 0 else "#2e6fb7" for v in vals])
        ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8); ax.axvline(0, color="k", lw=.6)
        for yy, v in zip(y, vals):
            ax.text(v + (0.01 if v >= 0 else -0.01), yy, f"{v:+.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7)
        ax.set_title(f"{r['name']} (age {r['age']:.0f}, {r['date'].date()})\n"
                     f"€{r['current_value_eur']/1e6:.1f}M → predicted €{pred[i]/1e6:.1f}M"
                     f" | actual €{r[TARGET]/1e6:.1f}M", fontsize=9)
        ax.set_xlabel("SHAP, log(future / current value)")
        lim = max(lim, max(abs(v) for v in vals) * 1.4)
        for f, v in zip(feats + ["other"], vals):
            out.append({"name": r["name"], "date": str(r["date"].date()), "feature": f,
                        "feature_value": str(r[f]) if f in rows.columns else "", "shap_log_ratio": round(v, 4)})
    for ax in axes:
        ax.set_xlim(-lim, lim)
    fig.tight_layout()
    st.pyplot(fig)
    st.caption(f"Expected log growth over the training set: {base_value:+.2f}. Red raises the forecast,"
               " blue lowers it. All panels share one scale so bars are comparable.")
    summary = pd.DataFrame([{
        "Player": rows.iloc[i]["name"], "Age": round(float(rows.iloc[i]["age"]), 1),
        "Current €M": round(float(rows.iloc[i]["current_value_eur"]) / 1e6, 2),
        "Predicted €M": round(float(pred[i]) / 1e6, 2),
        "Actual €M": round(float(rows.iloc[i][TARGET]) / 1e6, 2),
        "Error %": round((float(pred[i]) - float(rows.iloc[i][TARGET])) / float(rows.iloc[i][TARGET]) * 100, 1),
    } for i in range(n)])
    st.dataframe(summary, use_container_width=True)
    st.download_button("Download the SHAP table for these players (CSV)",
                       pd.DataFrame(out).to_csv(index=False), "shap_compare.csv", "text/csv")

st.caption("A statistical explanation of one forecast, not a guarantee and not a transfer fee."
           " Injuries, transfers and form changes are not predictable from this data.")
