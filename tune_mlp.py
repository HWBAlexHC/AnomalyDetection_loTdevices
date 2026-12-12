"""Hyperparameter tuning for the MLP, on fold-0 val rows only.

Each held-out group is tuned on its own view: fit on that view's fit rows,
scored on that view's val rows. Neither contains the held-out family, so it
can't help choose the setting it is later tested on as "unseen".

Tunes network size x L2 penalty (alpha), 9 settings, each over 3 seeds
because an MLP's result depends on its random starting weights.
A group keeps the current setting unless another one beats it by more than TIE_TOLERANCE.



Every setting is at the ceiling (recall at 1%
false alarms 0.992-0.9999, ROC-AUC 0.999-1.000), and no setting beats the current one by more than
the 0.01 tolerance, so we keep (64, 32) with alpha 1e-4. No change to mlp.py.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from data import IS_ATTACK, load_clean
from mlp import DEFAULTS, attack_scores, fit_model, val_summary
from splits import holdout_view, load_splits

DATA_PATH = "data/RT_IOT2022.csv"
SPLITS_PATH = "splits/splits_seed42.json"
RESULTS_DIR = Path("results")
VAL_FOLD = 0
SEEDS = (0, 1, 2)

GRID = {  # the two settings that matter most for a small MLP
    "hidden_layer_sizes": [(32,), (64, 32), (128, 64)],  # one small layer, current, wider
    "alpha": [1e-5, 1e-4, 1e-3],                          # weaker, current, stronger L2 penalty
}
CURRENT = {"hidden": str(DEFAULTS["hidden_layer_sizes"]), "alpha": str(DEFAULTS["alpha"])}  # what mlp.fit_model uses now
UNITS = {str(h): sum(h) for h in GRID["hidden_layer_sizes"]}  # total hidden neurons, for tie-breaks
TIE_TOLERANCE = 0.01  # a setting must beat current's mean recall by more than this to replace it


def score_setting(df: pd.DataFrame, view: dict, params: dict, seed: int) -> dict[str, float]:
    """Fit one setting with one seed on the view's fit rows and score it on the view's val rows."""
    pipe = fit_model(df, view, random_state=seed, **params)
    scores = attack_scores(pipe, df, view["val"])
    val_is_attack = df[IS_ATTACK].to_numpy()[view["val"]]
    at_1 = val_summary(scores, val_is_attack, target_fpr=0.01)
    at_2 = val_summary(scores, val_is_attack, target_fpr=0.02)
    return {
        "recall_fpr_01": at_1["seen_attack_recall"],
        "recall_fpr_02": at_2["seen_attack_recall"],
        "missed_fpr_01": round((1 - at_1["seen_attack_recall"]) * at_1["n_attack"]),
        "roc_auc": at_1["roc_auc"],
        "epochs": pipe.named_steps["clf"].n_iter_,  # 200 = stopped by max_iter, not early stopping
    }


def choose_per_group(table: pd.DataFrame) -> pd.DataFrame:
    """Keep current for a group unless another setting beats its mean recall by more than TIE_TOLERANCE."""
    chosen = []
    for group, rows in table.groupby("group"):
        is_current = (rows["hidden"] == CURRENT["hidden"]) & (rows["alpha"] == CURRENT["alpha"])
        current = rows[is_current].iloc[0]
        ranked = rows.assign(units=rows["hidden"].map(UNITS), a=pd.to_numeric(rows["alpha"]))
        # ties go to the smaller network, then the stronger penalty: the simpler model
        best = ranked.sort_values(["recall_fpr_01_mean", "units", "a"], ascending=[False, True, False],
                                  kind="stable").drop(columns=["units", "a"]).iloc[0]
        chosen.append(best if best["recall_fpr_01_mean"] > current["recall_fpr_01_mean"] + TIE_TOLERANCE else current)
    return pd.DataFrame(chosen)


def main() -> None:
    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)

    runs = []
    for group in splits["holdouts"]:
        view = holdout_view(df, splits, group, val_fold=VAL_FOLD)
        for hidden, alpha in itertools.product(GRID["hidden_layer_sizes"], GRID["alpha"]):
            for seed in SEEDS:
                row = score_setting(df, view, {"hidden_layer_sizes": hidden, "alpha": alpha}, seed)
                row.update(group=group, hidden=str(hidden), alpha=str(alpha), seed=seed)  # labels: group cleanly, print unrounded
                runs.append(row)
        print(f"done {group}")

    runs_df = pd.DataFrame(runs)
    metrics = ["recall_fpr_01", "recall_fpr_02", "missed_fpr_01", "roc_auc", "epochs"]
    table = runs_df.groupby(["group", "hidden", "alpha"])[metrics].agg(["mean", "std"])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table = table.reset_index()
    chosen = choose_per_group(table)

    RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(RESULTS_DIR / "mlp_tuning.csv", index=False)
    chosen.to_csv(RESULTS_DIR / "mlp_tuning_chosen.csv", index=False)

    print("\nAll settings (mean over seeds, each group scored on its own val rows):")
    print(table[["group", "hidden", "alpha", "recall_fpr_01_mean", "recall_fpr_01_std", "recall_fpr_02_mean",
                 "missed_fpr_01_mean", "roc_auc_mean", "epochs_mean"]].round(4).to_string(index=False))
    print("\nChosen per group:")
    print(chosen[["group", "hidden", "alpha", "recall_fpr_01_mean", "missed_fpr_01_mean", "roc_auc_mean"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()