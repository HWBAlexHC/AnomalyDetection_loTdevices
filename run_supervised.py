"""Run gradient boosting on all five held-out groups and save results to results/.

    python3 run_supervised.py               -> val only
    python3 run_supervised.py --final       -> also scores test rows: final results only
    python3 run_supervised.py --drop-ports  -> without the two port columns (shortcut check)

    Evetually also MLP:
    ....
"""
from __future__ import annotations

import argparse

import pandas as pd

from data import IS_ATTACK, load_clean
from gradient_boost import attack_scores, fit_model, val_summary
from isolation_forest import FINAL_KEYS
from run_isolation_forest import DATA_PATH, RESULTS_DIR, SPLITS_PATH, TARGET_FPRS, VAL_FOLD, pred_column, rows_frame
from splits import holdout_view, load_splits

MODEL_NAME = "gboost"


def run_group(
    df: pd.DataFrame, splits: dict, group: str, *, final: bool, drop_ports: bool
) -> tuple[list[dict], pd.DataFrame]:
    """Fit on one held-out group, pick thresholds on val, return summary rows and per row scores."""
    view = holdout_view(df, splits, group, val_fold=VAL_FOLD)
    pipe = fit_model(df, view, drop_ports=drop_ports)

    scores = {"val": attack_scores(pipe, df, view["val"])}
    val_is_attack = df[IS_ATTACK].to_numpy()[view["val"]]
    summaries = [
        {"model": MODEL_NAME, "drop_ports": drop_ports, "group": group, "val_fold": VAL_FOLD,
         "target_fpr": target, **val_summary(scores["val"], val_is_attack, target)}
        for target in TARGET_FPRS
    ]
    thresholds = {s["target_fpr"]: s["threshold"] for s in summaries}

    if final:  # test rows are only when --final
        for key in FINAL_KEYS:
            scores[key] = attack_scores(pipe, df, view[key])

    rows = pd.concat(
        [rows_frame(df, group, key, view[key], s, thresholds) for key, s in scores.items()],
        ignore_index=True,
    )
    return summaries, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradient boosting on all held-out groups.")
    parser.add_argument("--final", action="store_true", help="also score the test rows (final results only)")
    parser.add_argument("--drop-ports", action="store_true", help="remove id.orig_p / id.resp_p")
    args = parser.parse_args()

    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)
    RESULTS_DIR.mkdir(exist_ok=True)
    prefix = RESULTS_DIR / (MODEL_NAME + ("_noports" if args.drop_ports else ""))  # e.g results/gboost

    summaries, rows = [], []
    for group in splits["holdouts"]:
        print(f"running {group} ...")
        group_summaries, group_rows = run_group(df, splits, group, final=args.final, drop_ports=args.drop_ports)
        summaries.extend(group_summaries)
        rows.append(group_rows)

    summary_df = pd.DataFrame(summaries)
    rows_df = pd.concat(rows, ignore_index=True).assign(model=MODEL_NAME)
    is_val = rows_df["split"] == "val"

    summary_df.to_csv(f"{prefix}_val_summary.csv", index=False)
    rows_df[is_val].to_csv(f"{prefix}_val_rows.csv", index=False)
    print("\nVAL summary (seen attacks only):")
    print(summary_df[["group", "target_fpr", "false_alarm_rate", "seen_attack_recall", "roc_auc"]]
          .round(4).to_string(index=False))

    if args.final:
        final_df = rows_df[~is_val]
        final_df.to_csv(f"{prefix}_final_rows.csv", index=False)
        pred_cols = [pred_column(t) for t in TARGET_FPRS]
        flag_rates = final_df.groupby(["group", "split"])[pred_cols].mean().round(4)  # share of rows flagged
        flag_rates.to_csv(f"{prefix}_final_flag_rates.csv")
        print("\nFINAL share of rows flagged (test_normal = false alarms, others = recall):")
        print(flag_rates.to_string())

    print(f"\nwrote results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()