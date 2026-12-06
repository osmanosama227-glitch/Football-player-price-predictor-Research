"""Turn results/e13_subgroups.csv and results/e14_first_of_year.csv into paper-ready sentences.

Usage (after `experiments.py e13` and `experiments.py e14`):
    python src/research/summarize_new_results.py
Prints (1) a compact table and (2) two sentences with the real numbers, ready to paste into the paper
(Section V-B for the subgroups, Section VII for the sampling rule). Nothing is estimated here: every number is read
from the CSV files. Differences are RMSLE(HistGradientBoosting) minus RMSLE(baseline); negative = boosting is better.
"""
import sys
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results"


def sig(lo, hi):
    return "significant" if (hi < 0 or lo > 0) else "not significant"


def subgroups():
    d = pd.read_csv(R / "e13_subgroups.csv")
    g = d[d.model == "HistGradientBoosting"].copy()
    n = len(g)
    print(f"\n== e13: {n} groups (min size per group is set in e13) ==")
    cols = ["group_type", "group", "n", "RMSLE", "dRMSLE_vs_naive", "dRMSLE_vs_naive_lo95", "dRMSLE_vs_naive_hi95",
            "dRMSLE_vs_age", "dRMSLE_vs_age_lo95", "dRMSLE_vs_age_hi95"]
    print(g[cols].round(3).to_string(index=False))
    better_n = int((g.dRMSLE_vs_naive_hi95 < 0).sum()); better_a = int((g.dRMSLE_vs_age_hi95 < 0).sum())
    worse_a = g[g.dRMSLE_vs_age_lo95 > 0]
    tie_a = g[(g.dRMSLE_vs_age_lo95 <= 0) & (g.dRMSLE_vs_age_hi95 >= 0)]
    hi = g.loc[g.dRMSLE_vs_naive.idxmin()]; lo = g.loc[g.dRMSLE_vs_naive.idxmax()]
    s = (f"Subgroup results ({n} groups by age, current value, league group and position, each with at least "
         f"{int(g.n.min())} test samples): gradient boosting has a lower RMSLE than no change in all groups "
         if better_n == n else
         f"Subgroup results ({n} groups by age, current value, league group and position, each with at least "
         f"{int(g.n.min())} test samples): gradient boosting has a significantly lower RMSLE than no change in {better_n} of {n} groups ")
    s += (f"(95% intervals excluding zero in {better_n}), with the largest gain for {hi.group_type} {hi.group} "
          f"({hi.dRMSLE_vs_naive:+.3f}) and the smallest for {lo.group_type} {lo.group} ({lo.dRMSLE_vs_naive:+.3f}). "
          f"Against the age-adjusted baseline it is significantly better in {better_a} of {n} groups, "
          f"not distinguishable in {len(tie_a)}" + (f" ({', '.join(tie_a.group.astype(str))})" if 0 < len(tie_a) <= 6 else "") +
          f" and significantly worse in {len(worse_a)}" + (f" ({', '.join(worse_a.group.astype(str))})" if 0 < len(worse_a) <= 6 else "") + ".")
    print("\nPASTE (Section V-B):\n" + s)


def sampling():
    d = pd.read_csv(R / "e14_first_of_year.csv")
    r = d.set_index("model")
    gb = r.loc["HistGradientBoosting"]
    print("\n== e14: first valuation of each year ==")
    print(d[["model", "MAE_eur", "RMSLE", "direction_acc_pct", "n_train", "n_test"]].round(4).to_string(index=False))
    s = (f"With the first valuation of each calendar year as the sample (a rule known at the reference date; "
         f"{int(gb.n_train):,} training and {int(gb.n_test):,} test samples), gradient boosting reaches RMSLE {gb.RMSLE:.3f} "
         f"against {r.loc['Naive (no change)'].RMSLE:.3f} for no change and {r.loc['Age-adjusted baseline'].RMSLE:.3f} for the "
         f"age-adjusted baseline (differences {gb.dRMSLE_vs_naive:+.3f}, 95% CI {gb.dRMSLE_vs_naive_lo95:+.3f} to {gb.dRMSLE_vs_naive_hi95:+.3f}, and "
         f"{gb.dRMSLE_vs_age:+.3f}, CI {gb.dRMSLE_vs_age_lo95:+.3f} to {gb.dRMSLE_vs_age_hi95:+.3f}; {sig(gb.dRMSLE_vs_age_lo95, gb.dRMSLE_vs_age_hi95)} against the age baseline).")
    print("\nPASTE (Section VII, replacing 'a first-valuation rule was not tested'):\n" + s)


if __name__ == "__main__":
    for f, fn in [("e13_subgroups.csv", subgroups), ("e14_first_of_year.csv", sampling)]:
        if (R / f).exists():
            fn()
        else:
            print(f"missing results/{f}: run  python src/research/experiments.py {f[:3]}", file=sys.stderr)
