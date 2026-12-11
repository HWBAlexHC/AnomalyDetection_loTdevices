"""Run the Isolation Forest on all five held-out groups and save results to results/.

    python run_isolation_forest.py -> val only 
    python run_isolation_forest.py --final -> also scores test rows: final results only
"""
from __future__ import annotations

import argparse  # to read command-line flags like --final 
from pathlib import Path        

import numpy as np
import pandas as pd

from data import IS_ATTACK, LABEL, load_clean # LABEL = "Attack_type" column name
from isolation_forest import (                     
    FINAL_KEYS,
    anomaly_scores,
    build_pipeline,
    final_scores,
    normal_fit_positions,
    to_predictions,
    val_summary,
)
from splits import holdout_view, load_splits


DATA_PATH = "data/RT_IOT2022.csv"
SPLITS_PATH = "splits/splits_seed42.json"
RESULTS_DIR = Path("results")    
VAL_FOLD = 0
MAX_SAMPLES = 2048 #2048 for all groups (each chose it on its own val rows)
TARGET_FPRS = (0.01, 0.02) #report at both 1% and 2% false-alarm targets


def pred_column(target_fpr: float) -> str:
    """Column name for the 0/1 predictions at one target, for example 0.01 -> 'pred_fpr_01'."""
    return f"pred_fpr_{round(target_fpr * 100):02d}"


def rows_frame(
    df: pd.DataFrame,
    group: str,   # for instance "ARP_poisioning"
    split_name: str, # "val", "unseen_attack", "test_normal", ...
    positions: np.ndarray, # which rows of df were scored
    scores: np.ndarray, # their anomaly scores, same order
    thresholds: dict[float, float], # target_fpr -> threshold chosen on val
) -> pd.DataFrame:
    """One output row per scored row: where it came from, its score, and its predictions."""
    #building a DataFrame from a dict of columns. 
    out = pd.DataFrame(
        {
            "group": group,
            "split": split_name,
            "position": positions,                               
            "attack_type": df[LABEL].to_numpy()[positions], # family, for per-family recall
            "is_attack": df[IS_ATTACK].to_numpy()[positions],
            "score": scores,                                  
        }
    )
    # .items() gives key, value pairs. Adds one 0/1 column per target
    for target, threshold in thresholds.items():
        out[pred_column(target)] = to_predictions(scores, threshold)
    return out


def run_group(
    df: pd.DataFrame, splits: dict, group: str, *, final: bool
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame | None]:   
    """Fit, choose thresholds on val, and score one held-out group."""
    view = holdout_view(df, splits, group, val_fold=VAL_FOLD)
    pipe = build_pipeline(df, max_samples=MAX_SAMPLES) #fixed max_samples per group
    pipe.fit(df.iloc[normal_fit_positions(df, view)]) #normal fit rows only

    summary_rows = [] # list of dicts: one summary row per target
    thresholds = {} # dict: target_fpr -> threshold
    for target in TARGET_FPRS:
        summary = val_summary(pipe, df, view, method="fpr", target_fpr=target)
        thresholds[target] = summary["threshold"]
        #{**summary} copies all of summary's key/value pairs into the new dict,
        summary_rows.append({"group": group, "val_fold": VAL_FOLD, "target_fpr": target, **summary})

    #Per-row val output (scores + predictions at each threshold).
    val_scores = anomaly_scores(pipe, df, view["val"])
    val_rows = rows_frame(df, group, "val", view["val"], val_scores, thresholds)

    final_rows = None    
    if final:
        # Scores don't depend on the threshold, so call final_scores once and
        # then make predictions for each target with rows_frame.
        results = final_scores(pipe, df, view, thresholds[TARGET_FPRS[0]], final=True)
        final_rows = pd.concat(
            [
                rows_frame(df, group, key, results[key]["positions"], results[key]["scores"], thresholds)
                for key in FINAL_KEYS
            ],
            ignore_index=True,
        )
    return summary_rows, val_rows, final_rows


def main() -> None:
    # Command-line flags: --final = also score the test rows (final results only)
    parser = argparse.ArgumentParser(description="Isolation Forest on all held-out groups.")
    parser.add_argument(
        "--final", action="store_true", help="also score the test rows (final results only)"
    )
    args = parser.parse_args()

    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)
    RESULTS_DIR.mkdir(exist_ok=True)          
    all_summaries, all_val_rows, all_final_rows = [], [], []# three empty lists at once
    # splits["holdouts"] is a dict; looping over it gives the 5 group names in order
    for group in splits["holdouts"]:
        print(f"running {group} ...")
        # Unpacking the 3 returned values into 3 variables.
        summary_rows, val_rows, final_rows = run_group(df, splits, group, final=args.final)
        all_summaries.extend(summary_rows)  
        all_val_rows.append(val_rows)         
        if final_rows is not None:            
            all_final_rows.append(final_rows)

    #A list of dicts becomes a table: each dict is a row, its keys are columns.
    summary_df = pd.DataFrame(all_summaries)
    # index=False to ensure we don't write pandas' row numbers as an extra column
    summary_df.to_csv(RESULTS_DIR / "iforest_val_summary.csv", index=False)
    pd.concat(all_val_rows, ignore_index=True).to_csv(
        RESULTS_DIR / "iforest_val_rows.csv", index=False
    )
    print("\nVAL summary (seen attacks only):")
    # df[[list of names]] selects those columns, .round(4) rounds every number,
    # .to_string(index=False) prints the table without row numbers.
    print(
        summary_df[
            ["group", "target_fpr", "false_alarm_rate", "seen_attack_recall", "roc_auc"]
        ].round(4).to_string(index=False)
    )

    if args.final:
        final_df = pd.concat(all_final_rows, ignore_index=True)
        final_df.to_csv(RESULTS_DIR / "iforest_final_rows.csv", index=False)
        pred_cols = [pred_column(t) for t in TARGET_FPRS]   # list comprehension again
        # groupby so that for each group + split pair, take the mean of
        # the 0/1 prediction columns = the share of rows flagged.
        # test_normal      -> false-alarm rate
        #unseen_attack    -> recall on the never-seen family (the key result)
        #test_seen_attack -> recall on seen families
        flag_rates = final_df.groupby(["group", "split"])[pred_cols].mean().round(4)
        flag_rates.to_csv(RESULTS_DIR / "iforest_final_flag_rates.csv")
        print("\nFINAL share of rows flagged (test_normal = false alarms, others = recall):")
        print(flag_rates.to_string())

    print(f"\nwrote results to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()