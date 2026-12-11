"""Hyperparameter tuning for the Isolation Forest, on fold-0 val rows only.

Each held-out group is tuned on its OWN view's val rows, which never contain
that group's attack families, so a family can't help choose the setting it is
later tested on as "unseen".

"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data import load_clean
from isolation_forest import build_pipeline, normal_fit_positions, val_summary
from splits import holdout_view, load_splits

DATA_PATH = "data/RT_IOT2022.csv"
SPLITS_PATH = "splits/splits_seed42.json"
RESULTS_DIR = Path("results")
VAL_FOLD = 0
SEEDS = (0, 1, 2)
N_ESTIMATORS = 200 #fixed
MAX_SAMPLES_GRID = [256, 512, 1024, 2048, 4096]
TIE_TOLERANCE = 0.01

#returns a list of 5 rows, one for each held out group
def score_one_run(pipe, df, views) -> list[dict]:
    """One row per held-out group, each scored only on that group's own val rows."""
    rows = []
    for group, view in views.items():
        at_1 = val_summary(pipe, df, view, target_fpr=0.01)
        at_2 = val_summary(pipe, df, view, target_fpr=0.02)
        rows.append(
            {
                "group": group,
                "recall_fpr_01": at_1["seen_attack_recall"],
                "recall_fpr_02": at_2["seen_attack_recall"],
                "roc_auc": at_1["roc_auc"],
            }
        )
    return rows


def choose_per_group(table: pd.DataFrame) -> pd.DataFrame:
    """For each group: the smallest max_samples within TIE_TOLERANCE of that group's best."""
    chosen = []
    for group, rows in table.groupby("group"):
        best = rows["recall_fpr_01_mean"].max()
        close = rows[rows["recall_fpr_01_mean"] >= best - TIE_TOLERANCE]
        chosen.append(close.sort_values("max_samples").iloc[0])
    return pd.DataFrame(chosen)


def main() -> None:
    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)
    views = {g: holdout_view(df, splits, g, val_fold=VAL_FOLD) for g in splits["holdouts"]}
    normal = normal_fit_positions(df, next(iter(views.values())))

    runs = []
    for max_samples in MAX_SAMPLES_GRID:
        for seed in SEEDS:
            pipe = build_pipeline(
                df, n_estimators=N_ESTIMATORS, max_samples=max_samples, random_state=seed
            )
            pipe.fit(df.iloc[normal])
            for row in score_one_run(pipe, df, views):
                row.update(max_samples=max_samples, seed=seed)
                runs.append(row)
        print(f"done max_samples={max_samples}")

    runs_df = pd.DataFrame(runs)
    table = (
        runs_df.groupby(["group", "max_samples"])[["recall_fpr_01", "recall_fpr_02", "roc_auc"]]
        .agg(["mean", "std"])
    )
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table = table.reset_index()

    chosen = choose_per_group(table)

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "iforest_tuning.csv", index=False)
    chosen.to_csv(RESULTS_DIR / "iforest_tuning_chosen.csv", index=False)

    print("\nAll settings (each group scored on its own val rows):")
    print(table.round(3).to_string(index=False))
    print("\nChosen per group:")
    print(chosen[["group", "max_samples", "recall_fpr_01_mean", "recall_fpr_02_mean", "roc_auc_mean"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()