"""Combined detector: flag a flow if either gradient boosting OR Isolation Forest flags it.

    python combine.py             # all groups, 5 folds
    python combine.py --folds 1   # quick check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import IS_ATTACK, load_clean
from evaluation import FPR_BUDGET, detection_rate, threshold_at_fpr
from run_evaluation import gboost_scorer, iforest_scorer
from splits import holdout_view, load_splits


def normal_rank(normal_scores: np.ndarray):
    """f(s) = share of normal validation scores strictly below s (0 to 1)."""
    ref = np.sort(normal_scores)
    return lambda s: np.searchsorted(ref, s, side="left") / len(ref)


def run(df, splits, folds, budget: float) -> pd.DataFrame:
    attack = df[IS_ATTACK].to_numpy()
    rows = []
    for group in splits["holdouts"]:
        for fold in folds:
            view = holdout_view(df, splits, group, val_fold=fold)
            val = view["val"]
            parts = {"normal": val[~attack[val]], "seen": val[attack[val]], "unseen": view["unseen_attack"]}

            gb, iso = gboost_scorer(df, view), iforest_scorer(df, view)
            s_gb = {k: gb(idx) for k, idx in parts.items()}
            s_if = {k: iso(idx) for k, idx in parts.items()}

            flags = {}
            # single models at the full budget (for comparison, same fits)
            for name, s in (("gradient_boosting", s_gb), ("isolation_forest", s_if)):
                thr = threshold_at_fpr(s["normal"], budget)
                flags[name] = {k: s[k] > thr for k in parts}
            # or_half: half the budget each, flag if either fires
            t_gb = threshold_at_fpr(s_gb["normal"], budget / 2)
            t_if = threshold_at_fpr(s_if["normal"], budget / 2)
            flags["or_half"] = {k: (s_gb[k] > t_gb) | (s_if[k] > t_if) for k in parts}
            # or_max: same scale, larger of the two, one cutoff at exactly the budget
            r_gb, r_if = normal_rank(s_gb["normal"]), normal_rank(s_if["normal"])
            comb = {k: np.maximum(r_gb(s_gb[k]), r_if(s_if[k])) for k in parts}
            thr = threshold_at_fpr(comb["normal"], budget)
            flags["or_max"] = {k: comb[k] > thr for k in parts}

            for method, f in flags.items():
                rows.append({"group": group, "fold": fold, "method": method,
                             "false_alarm": f["normal"].mean(),
                             "seen_recall": f["seen"].mean(),
                             "unseen_detection": f["unseen"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--budget", type=float, default=FPR_BUDGET)
    ap.add_argument("--out", default="results/combined.csv")
    args = ap.parse_args()

    df, _ = load_clean("data/RT_IOT2022.csv")
    splits = load_splits("splits/splits_seed42.json", df)
    folds = range(splits["n_folds"] if args.folds is None else args.folds)
    res = run(df, splits, folds, args.budget)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    order = ["gradient_boosting", "isolation_forest", "or_half", "or_max"]

    print(f"budget {args.budget:.1%} of normal validation flows\n")
    print("1. False alarms and seen-attack recall (validation, mean over groups and folds)")
    print(res.groupby("method")[["false_alarm", "seen_recall"]].mean().loc[order].round(4).to_string())
    print("\n2. Unseen detection, mean (sd) over folds")
    m = res.pivot_table(index="group", columns="method", values="unseen_detection", aggfunc="mean")[order]
    s = res.pivot_table(index="group", columns="method", values="unseen_detection", aggfunc="std")[order]
    print((m.round(3).astype(str) + " (" + s.round(3).astype(str) + ")").to_string())
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()