"""Evaluate every model the same way, on every held-out group and fold.

    python run_evaluation.py                 # all groups, all 5 folds, 1% budget
    python run_evaluation.py --folds 1       # quick check on fold 0 only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import IS_ATTACK, LABEL, load_clean
from evaluation import (
    FPR_BUDGET,
    auc_normal_vs_attack,
    detection_rate,
    threshold_at_fpr,
)
from splits import holdout_view, load_splits

from isolation_forest import build_pipeline, normal_fit_positions, anomaly_scores
from gradient_boost import fit_model, attack_scores
import mlp
from baselines import logistic_scorer, tree_scorer, zscore_scorer


def iforest_scorer(df, view):
    pipe = build_pipeline(df)
    pipe.fit(df.iloc[normal_fit_positions(df, view)])
    return lambda idx: anomaly_scores(pipe, df, idx)


def gboost_scorer(df, view):
    pipe = fit_model(df, view)
    return lambda idx: attack_scores(pipe, df, idx)


def mlp_scorer(df, view):
    pipe = mlp.fit_model(df, view)
    return lambda idx: mlp.attack_scores(pipe, df, idx)


MODELS = {
    "gradient_boosting": gboost_scorer,
    "mlp": mlp_scorer,
    "isolation_forest": iforest_scorer,
    "baseline_tree": tree_scorer,
    "baseline_logistic": logistic_scorer,
    "baseline_zscore": zscore_scorer,
}


def run(df, splits, models, holdouts=None, folds=None, fpr: float = FPR_BUDGET) -> pd.DataFrame:
    holdouts = holdouts or list(splits["holdouts"])
    folds = range(splits["n_folds"]) if folds is None else folds
    attack = df[IS_ATTACK].to_numpy()
    fam = df[LABEL].to_numpy()
    rows = []

    for group in holdouts:
        for fold in folds:
            view = holdout_view(df, splits, group, val_fold=fold)
            val = view["val"]
            val_normal, val_seen = val[~attack[val]], val[attack[val]]
            unseen = view["unseen_attack"]
            unseen_fam = fam[unseen]
            members = splits["holdouts"][group]

            for model_name, fit_scorer in models.items():
                score = fit_scorer(df, view)
                s_norm, s_seen, s_unseen = score(val_normal), score(val_seen), score(unseen)
                thr = threshold_at_fpr(s_norm, fpr)
                seen_detection = detection_rate(s_seen, thr)

                parts = [("ALL", np.ones(len(unseen), dtype=bool))]
                if len(members) > 1:
                    parts += [(f, unseen_fam == f) for f in members]
                for label, mask in parts:
                    rows.append(
                        {
                            "holdout": group,
                            "family": label,
                            "fold": fold,
                            "model": model_name,
                            "fpr_budget": fpr,
                            "n_val_normal": int(len(s_norm)),
                            "n_unseen": int(mask.sum()),
                            "detection": detection_rate(s_unseen[mask], thr),
                            "auc": auc_normal_vs_attack(s_norm, s_unseen[mask]),
                            "seen_attack_detection": seen_detection,
                        }
                    )
    return pd.DataFrame(rows)


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread over folds."""
    out = res.groupby(["holdout", "family", "model"]).agg(
        n_unseen=("n_unseen", "first"),
        detection=("detection", "mean"),
        detection_sd=("detection", "std"),
        auc=("auc", "mean"),
        seen_detection=("seen_attack_detection", "mean"),
    )
    return out.round(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/RT_IOT2022.csv")
    ap.add_argument("--splits", default="splits/splits_seed42.json")
    ap.add_argument("--fpr", type=float, default=FPR_BUDGET)
    ap.add_argument("--folds", type=int, default=None, help="use only the first N folds")
    ap.add_argument("--out", default="results/evaluation.csv")
    args = ap.parse_args()

    df, _ = load_clean(args.data)
    splits = load_splits(args.splits, df)
    folds = None if args.folds is None else range(args.folds)
    res = run(df, splits, MODELS, folds=folds, fpr=args.fpr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(f"false-alarm budget: {args.fpr:.0%} of normal validation flows")
    print(summarize(res).to_string())


if __name__ == "__main__":
    main()