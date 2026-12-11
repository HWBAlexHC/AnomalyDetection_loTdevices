"""Hyperparameter tuning for gradient boosting, on fold-0 val rows only.

Each held-out group is tuned on its own view: fit on that view's fit rows,
scored on that view's val rows. Neither contains the held-out family, so it
can't help choose the setting it is later tested on as "unseen".

additionally:
Tuned gradient boosting the same way as Isolation Forest: 9 settings (learning rate x max leaf nodes), 
each group fit and scored on its own fold-0 val rows. Every setting is at the ceiling (ROC-AUC 1.000, 0-9 missed attacks out of 2.5k-17k), 
so we keep the current settings. Thus, we make no change to gradient_boost.py or any results.



"""
from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from data import IS_ATTACK, load_clean
from features import build_preprocessor
from gradient_boost import attack_scores, val_summary
from splits import holdout_view, load_splits

DATA_PATH = "data/RT_IOT2022.csv"
SPLITS_PATH = "splits/splits_seed42.json"
RESULTS_DIR = Path("results")
VAL_FOLD = 0
RANDOM_STATE = 42

GRID = { #tunes the two settings that matter most for boosted trees
    "learning_rate": [0.05, 0.1, 0.2],
    "max_leaf_nodes": [15, 31, 63],
}
CURRENT = {"learning_rate": 0.1, "max_leaf_nodes": 31}  # what gradient_boost.fit_model uses now
TIE_TOLERANCE = 0.001  # a setting must beat currents's recall by more than this to replace it


def build_model(df: pd.DataFrame, params: dict) -> Pipeline:
    """Same pipeline as gradient_boost.fit_model, plus the settings being tested."""
    return Pipeline(
        [
            ("prep", build_preprocessor(df, log_scale=False)),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,
                    early_stopping=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    **params,
                ),
            ),
        ]
    )


#fit rows include seen attacks but never the held out family
def score_setting(df: pd.DataFrame, view: dict, params: dict) -> dict[str, float]:
    """Fit one setting on the view's fit rows and score it on the view's val rows."""
    is_attack = df[IS_ATTACK].to_numpy()
    pipe = build_model(df, params)
    pipe.fit(df.iloc[view["fit"]], is_attack[view["fit"]])

    scores = attack_scores(pipe, df, view["val"])
    val_is_attack = is_attack[view["val"]]
    at_1 = val_summary(scores, val_is_attack, target_fpr=0.01)
    at_2 = val_summary(scores, val_is_attack, target_fpr=0.02)
    return {
        "recall_fpr_01": at_1["seen_attack_recall"],
        "recall_fpr_02": at_2["seen_attack_recall"],
        "missed_fpr_01": round((1 - at_1["seen_attack_recall"]) * at_1["n_attack"]),
        "roc_auc": at_1["roc_auc"],
        "n_attack": at_1["n_attack"],
    }


#if best setting beats the current by more than the tie tolerance then we choose it, otherewise the group keeps the current setting.
def choose_per_group(table: pd.DataFrame) -> pd.DataFrame:
    """Keep current for a group unless another setting beats it by more than TIE_TOLERANCE."""
    chosen = []
    for group, rows in table.groupby("group"):
        is_current = (rows["learning_rate"] == CURRENT["learning_rate"]) & (
            rows["max_leaf_nodes"] == CURRENT["max_leaf_nodes"]
        )
        current = rows[is_current].iloc[0]
        best = rows.sort_values("recall_fpr_01", ascending=False).iloc[0]
        if best["recall_fpr_01"] > current["recall_fpr_01"] + TIE_TOLERANCE:
            chosen.append(best)
        else:
            chosen.append(current)
    return pd.DataFrame(chosen)


def main() -> None:
    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)

    rows = []
    for group in splits["holdouts"]:
        view = holdout_view(df, splits, group, val_fold=VAL_FOLD)
        for learning_rate, max_leaf_nodes in itertools.product(
            GRID["learning_rate"], GRID["max_leaf_nodes"]
        ):
            params = {"learning_rate": learning_rate, "max_leaf_nodes": max_leaf_nodes}
            row = score_setting(df, view, params)
            row.update(group=group, **params)
            rows.append(row)
        print(f"done {group}")

    table = pd.DataFrame(rows)[
        ["group", "learning_rate", "max_leaf_nodes",
         "recall_fpr_01", "recall_fpr_02", "missed_fpr_01", "n_attack", "roc_auc"]
    ]
    chosen = choose_per_group(table)

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "gboost_tuning.csv", index=False)
    chosen.to_csv(RESULTS_DIR / "gboost_tuning_chosen.csv", index=False)

    print("\nAll settings (each group scored on its own val rows):")
    print(table.round(4).to_string(index=False))
    print("\nChosen per group:")
    print(chosen[["group", "learning_rate", "max_leaf_nodes", "recall_fpr_01", "missed_fpr_01", "roc_auc"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()