# Football Player Market Value Forecaster

Forecasts a player's Transfermarkt market value **6, 12 and 24 months ahead** from point-in-time information
(last-12-month statistics, career totals, age, position, league and the player's valuation history), and audits
the usual "estimate the current value from one snapshot" setting.
The repository contains a Streamlit app and every experiment behind the paper
*Beyond Peak Value: A Leakage-Aware Benchmark for Forecasting Football Player Market Values* (link: add when available).

## Quick start (app)
1. `pip install -r requirements.txt`
2. `python src/download_data.py`   (or put the three Transfermarkt files in `data/raw/`)
3. `python src/build_dataset.py`
4. `python src/train.py`
5. `streamlit run src/app.py`

To explain one player's forecast instead of forecasting it, run the SHAP explorer (see below):
`streamlit run src/shap_explorer.py`

## Data
| Data | Used for | Where it comes from |
|------|----------|---------------------|
| Transfermarkt open dataset (`players`, `player_valuations`, `appearances`) | training, forecasting benchmark | https://github.com/dcaribou/transfermarkt-datasets (CC0 - confirm the licence on that page). Downloaded by `src/download_data.py`. Snapshot used in the paper: valuations up to 12 June 2026, appearances up to 28 June 2026. **Record your download date.** |
| FE005322 (`final_data.csv`, 10,754 players) | replication of Eissa & Shiha | third-party; **not included**. Kaggle: <https://www.kaggle.com/datasets/khanghunhnguyntrng/football-players-transfer-fee-prediction-dataset> (`final_data.csv`, Transfermarkt scrape of 10 June 2023). Save as `data/raw/fe005322_final_data.csv` |
| SoFIFA (`sofifa2019-dataset.xlsx`, 491 players; the year comes from the file name, the snapshot date is not documented) | replication of Eissa & Shiha | third-party; **not included**. The 491-player FIFA 19 / real-world statistics file (53 columns) is listed as OpenML dataset 43604 ("FootballPlayersDataset"): <https://www.openml.org/search?type=data&status=active&id=43604>. Save as `data/raw/sofifa2019.xlsx` (convert from ARFF/CSV if needed; check 491 rows) |

Check the licence of the third-party files before redistributing them. Labels are Transfermarkt market-value
*estimates*, not transfer fees. API keys (if you use `src/api_football.py`) must stay in environment variables.

## Reproducibility
`src/download_data.py` always fetches the *current* Transfermarkt snapshot, so numbers drift over time. The paper uses the
snapshot with valuations up to 12 June 2026. After downloading, run `python src/snapshot_info.py`: it compares the counts quoted in
the paper (players, valuations, appearances, date ranges) with your files and writes SHA-256 hashes to `results/data_snapshot.json`.
Archive the code and `results/` on Zenodo (GitHub release -> Zenodo) and cite that DOI and the commit hash in the paper.

## Method in brief
- **Task:** a sample is a player at reference date D; the target is the valuation closest to D + h (h = 182, 365 or 730 days, +-120 days). One sample per player and calendar year (the last valuation of the year in the paper; `SAMPLING=first` selects the first one instead, see `e14`).
- **No leakage:** features use only information before D; statistics are cumulative sums strictly before D.
- **Purged chronological split:** with c = latest reference date - 365 days, train on samples whose *target* date is <= c, test on samples with reference date > c (`results/e11_split_counts.csv`).
- **Growth target:** models with value information predict log(future / current value); benchmarks are "no change" and an age-adjusted persistence baseline (median growth by age; ages with fewer than 30 training rows use the overall median).
- **Metrics:** MAE, RMSE, R2, RMSLE, median APE and direction accuracy (judged only where the value changed; reference = share of changed values that fell).

## Reproducing the paper
Run from the repository root. Results are written to `results/`. Approximate run times on one CPU core are in brackets.

| id | what it produces | paper |
|----|------------------|-------|
| `experiments.py e1` | same-snapshot nowcast on Transfermarkt with/without peak value (+ `e1_peak_share.csv`) [~2 min] | V-A |
| `experiments.py e2` | 6/12/24-month benchmark, purged split, bootstrap CIs [~8 min + dataset builds] | V-B, Tables II-III |
| `experiments.py e4` | ablation of feature groups (HistGradientBoosting) [~2 min] | V-C |
| `experiments.py e5` | rolling-origin evaluation, test years 2017-2024, Wilcoxon [~4 min] | V-B |
| `experiments.py e6` | SHAP analysis (XGBoost, 2,000 test samples) [~2 min] | V-E |
| `experiments.py e7` | 110-candidate tuning (40 HGB, 40 XGBoost, 30 CatBoost) [~20 min] | V-D |
| `experiments.py e10` | age-adjusted persistence baseline (3 horizons and 8 test years) + paired bootstrap of gradient boosting vs. that baseline (`e10_bootstrap_vs_age.csv`) [~2 min] | V-B |
| `experiments.py e11` | sample counts per horizon: all / train / test / purged [seconds] | IV-B |
| `experiments.py e13` | error breakdown of the 12-month benchmark by age band, current-value band, league group (top-5 vs. other) and position; groups use only information known at the reference date (`e13_subgroups.csv`) [~3 min] | V-B (subgroups) |
| `experiments.py e14` | robustness to the sampling rule: first instead of last valuation of each calendar year (`e14_first_of_year.csv`; builds `dataset_first.csv`) [~5 min] | VII |
| `summarize_new_results.py` | reads `e13_subgroups.csv` and `e14_first_of_year.csv` and prints paper-ready sentences with the real numbers [seconds] | V-B, VII |
| `snapshot_info.py` | checks the dataset totals quoted in Section III against your raw files and records SHA-256 hashes [~1 min] | III |
| `replicate_paper.py e8` | FE005322: CatBoost with/without peak value and identifiers, 5 seeds (+ `e8_dataset_stats.csv`) [~5 min] | V-A |
| `replicate_paper.py e9` | SoFIFA 2019: config A = 49 usable features, A2 = all 52 columns incl. index, ID, name as in the original paper [~3 min] | V-A |
| `replicate_paper.py e12` | exact protocol of Eissa & Shiha: 1,000 iterations, early stopping on the **test set** -> R2 0.9389, MAE 881,269, best iteration 894 (reproduced exactly); compared with no early stopping and with early stopping on a 15% validation split of the training data (R2 0.9378) | V-A |

## Additional experiments — December 2026

New code in `src/research/short_horizons_scouting.py`, `src/research/shap_player.py` and `src/shap_explorer.py`.
Results were generated 5 December 2026 on the June 2026 snapshot (50,149 players, 656,301 valuations,
1,894,350 appearances; valuations to 12 June 2026), on Python 3.14.7 — the project was made for Python 3.12,
so numbers may shift slightly vs the original run. `e13`, `e14` and `e10` (listed above) now have their
result files in `results/`; `summarize_new_results.py` runs as sent.

| id | what it does | headline result |
|----|--------------|-----------------|
| `short_horizons_scouting.py` e2_short | e2 benchmark at 30 / 60 / 120 days, same models and purged split (`e2_short_horizons.csv`, `e2_short_bootstrap.csv`, `e2_short_target_gaps.csv`) | **Diagnostic only — do not report as short-horizon forecasts.** The dataset keeps one valuation per player per year, and the target is the nearest valuation within ±120 days, so for 30 days the median target gap is 0 days, only 0.14% of targets are really ~30 days after the reference date, and only 1 of 13,426 test values changed. A proper short-horizon test built from *all* valuations is e22 (`short_horizons_true.py`, below). |
| `short_horizons_scouting.py` e15 | Three evaluation protocols at 365 days (`e15_protocols_pinned_env.csv`, the file behind Table VII of the paper; `e15_protocols.csv` is the Python 3.14 run): **A** known-player temporal, **B** player-disjoint (20% of players held out entirely, seed 42), **C** newly observed players (first seen after the cutoff) | A: HGB RMSLE 0.472 (n=5,802). B: HGB 0.468 (n=1,189) — no worse than A when the current value is included. C: HGB 0.613 (n=1,246, R² 0.69 vs 0.86); stats-only collapses in C (RMSLE 1.062, R² 0.18). |
| `short_horizons_scouting.py` e6b | SHAP waterfalls for the two e6 players: largest predicted rise and largest predicted fall (`e6b_shap_players.csv`, `e6b_shap_waterfall_*.png`) | Abdoul Koné, age 20, €0.5M → predicted €1.50M, actual €5.0M (age SHAP +0.43). Necip Uysal, age 34, €0.55M → predicted €0.26M, actual €0.20M (age SHAP −0.43). |
| `src/shap_explorer.py` | Streamlit app: pick **any** player in `dataset.csv` (66,192 rows), pick a reference date, see forecast, actual value and a SHAP waterfall + top-10 table | Tested on Bukayo Saka (€150M → predicted €174.8M, actual €130M) and Erling Haaland (€200M → predicted €211.5M, actual €200M). |
| `src/research/shap_player.py` | CLI for one player: `python src/research/shap_player.py --player "Bukayo Saka"` (or `--player-id 433177`); saves `results/shap_player_<id>.png/.csv` | Same XGBoost 12-month model as e6/e6b; SHAP is in log-ratio units, log(future / current value). |

**Note on the app model:** `models/*.joblib` is gitignored, so `best_model.joblib` is *not* in the repo.
Run `python src/train.py` locally first, otherwise `src/app.py` reports "No trained model found".
On the 12-month test set the trained models are HistGradientBoosting in both feature sets
(with current value: MAE €1,979,292, RMSLE 0.472; stats only: MAE €3,690,325, RMSLE 0.883;
see `results/e2_horizons.csv`, the file behind Table II of the paper, produced in the pinned environment).
Retraining with `python src/train.py` on another Python or library version can shift the numbers slightly:
the Python 3.14 run saved in `models/metrics.csv` gives RMSLE 0.473. `data/processed/` is also gitignored, so the built datasets
(`dataset_h30.csv`, `dataset_h60.csv`, `dataset_h120.csv`, `dataset_first.csv`, `dataset_h730.csv`)
are reproducible from `data/raw/` and are not committed.

Figures: `python src/research/make_figures.py` (wide versions) and `python src/research/make_figures_ieee.py`
(single-column versions used in the IEEE paper). They need the results of e2, e4, e5, e8 and e9 and recompute the SHAP values.
`e3` (5-candidate tuning) is superseded by e7; its old outputs are in `results/archive_e3_5candidates/`.

**Reproducibility notes**
- All random seeds are fixed and CatBoost runs with `thread_count=1`. The saved tables in `results/` were re-generated from scratch and match.
- Package versions are pinned in `requirements.txt`. Other versions may change numbers slightly.
- Small-sample sensitivity: on SoFIFA (99 test players) the seed-42 R2 varies by about +-0.008 with column order inside CatBoost (0.981-0.989 for the 52-column run); use the five-seed mean.

## Experiments for the revised paper (e15b–e22)

Run from the repository root (single CPU core; approximate times).

| id | what it produces | paper section |
|----|------------------|---------------|
| `python src/research/protocols_bootstrap.py` | paired bootstrap CIs for protocols A/B/C -> `e15b_protocol_bootstrap.csv` [~3 min] | V-I, Table VII |
| `python src/research/experiments_extra.py e16` | player-level bootstrap (independence) + share of falls by target year (COVID) [~2 min] | IV-C, V-B |
| `python src/research/experiments_extra.py e17` | momentum baselines at 6/12/24 months and per rolling year [~6 min] | V-B, Table II |
| `python src/research/experiments_extra.py e18` | 90% prediction intervals (split conformal, CQR, Mondrian) + subgroup coverage [~3 min] | V-F, Table IV |
| `python src/research/experiments_extra.py e19` | Spearman and top-decile precision (all / under 23) [~5 min] | V-G, Table V |
| `python src/research/experiments_extra2.py e20` | sampling sensitivity + survivorship (builds `data/processed/candidates_tol365.csv`) [~15 min] | V-H, Table VI |
| `python src/research/experiments_extra2.py e21` | GRU / MLP sequence-model check (needs the pinned `jax`, `jaxlib`, `optax` from `requirements.txt`) [~2 min] | V-D |
| `python src/research/make_fig2_momentum.py` | Fig. 2 with the age and age + damped momentum baselines (needs e2, e5, e17) | Fig. 2 |

Notes
- `results/e15_protocols_pinned_env.csv` is a re-run of `e15()` in the pinned environment (Python 3.12, scikit-learn 1.9.1); Table VII of the paper uses it. The Python 3.14 run on the laptop agrees within 0.005 RMSLE.
- HistGradientBoosting uses an internal random validation split (early stopping is on above 10,000 rows), so RMSLE can move by 0.001-0.002 with row order or library version.
- Short horizons (30/60/120 days): use e22 below, not e2_short. With one valuation per player per year the e2_short target is the reference valuation itself for 100% / 86% / 54% of test samples.
- e21 needs `jax`, `jaxlib` and `optax` (pinned in `requirements.txt`); with those versions on Python 3.12.3 it reproduces `results/e21_sequence_model.csv` exactly.

### e22 — true short horizons and SHAP for named players (paper Section V-J, Fig. 5)

| command | what it produces | time |
|---|---|---|
| `python src/research/short_horizons_true.py build` | features at every valuation (186,414 reference rows) -> `data/processed/refs_all_valuations.pkl` (gitignored) | ~10 s |
| `python src/research/short_horizons_true.py run 30\|60\|120 in_force` | valuation in force at D + h, protocols A/B/C and players valued >= EUR 20M | ~2 min each |
| `python src/research/short_horizons_true.py run 30\|60\|120 fresh` | new valuation within ±10/15/30 days of D + h ("revision" target) | seconds |
| `python src/research/short_horizons_true.py merge` | `results/e22_true_short_horizons.csv` (`e22_valuation_resolution.csv` holds the label-resolution table) | seconds |
| `python src/research/shap_compare_players.py --players "Lamine Yamal" "Luka Modric" --stack` | SHAP comparison of any players in `dataset.csv` (`--stack` = single-column Fig. 5) | ~10 s |
| `streamlit run src/shap_explorer.py` | web UI, **Single player** or **Compare players** (2-4) | first run trains XGBoost once |

Finding: Transfermarkt re-issues a valuation after a median of 164 days, so only 0.4% / 2.7% / 29.1% of valuations change within 30 / 60 / 120 days. No test value changes at 30 days (no change is unbeatable), at 60 days no change still wins, at 120 days gradient boosting beats no change (RMSLE 0.198 vs 0.220).

## Known limitations
Transfermarkt values are crowd-influenced estimates that change in steps; players who lose a valuation drop out of
the data; appearance data mainly cover top European competitions; contract length and international caps exist only
as current snapshots and are therefore not used.

## Licence and citation
Code: MIT (see `LICENSE`). Please cite the paper and use `CITATION.cff`.
