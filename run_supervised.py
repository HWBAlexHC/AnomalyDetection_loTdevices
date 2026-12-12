"""Run the supervised models (gradient boosting, MLP) on all five held-out groups and save results to results/.

    python3 run_supervised.py                      -> both models, val only
    python3 run_supervised.py --models mlp         -> one model only (gboost or mlp)
    python3 run_supervised.py --final              -> also scores test rows... final results only
    python3 run_supervised.py --drop-ports         -> without the two port columns (shortcut check)
"""
from __future__ import annotations

import argparse
from types import ModuleType

import pandas as pd

import gradient_boost
import mlp
from data import IS_ATTACK, load_clean
from isolation_forest import FINAL_KEYS
from run_isolation_forest import DATA_PATH, RESULTS_DIR, SPLITS_PATH, TARGET_FPRS, VAL_FOLD, pred_column, rows_frame
from splits import holdout_view, load_splits

# each module has the same fit_model / attack_scores / val_summary, so the runner treats them alike
MODELS: dict[str, ModuleType] = {"gboost": gradient_boost, "mlp": mlp}


def run_group(
    df: pd.DataFrame, splits: dict, group: str, name: str, *, final: bool, drop_ports: bool
) -> tuple[list[dict], pd.DataFrame]:
    """Fit one model on one held-out group, pick thresholds on val, return summary rows and per row scores."""
    model = MODELS[name]
    view = holdout_view(df, splits, group, val_fold=VAL_FOLD)
    pipe = model.fit_model(df, view, drop_ports=drop_ports)

    scores = {"val": model.attack_scores(pipe, df, view["val"])}
    val_is_attack = df[IS_ATTACK].to_numpy()[view["val"]]
    summaries = [
        {"model": name, "drop_ports": drop_ports, "group": group, "val_fold": VAL_FOLD,
         "target_fpr": target, **model.val_summary(scores["val"], val_is_attack, target)}
        for target in TARGET_FPRS
    ]
    thresholds = {s["target_fpr"]: s["threshold"] for s in summaries}

    if final:  # test rows are only touched with --final
        for key in FINAL_KEYS:
            scores[key] = model.attack_scores(pipe, df, view[key])

    rows = pd.concat(
        [rows_frame(df, group, key, view[key], s, thresholds) for key, s in scores.items()],
        ignore_index=True,
    )
    return summaries, rows


def run_model(df: pd.DataFrame, splits: dict, name: str, *, final: bool, drop_ports: bool) -> None:
    """Run one model on every held-out group and write its CSVs."""
    prefix = RESULTS_DIR / (name + ("_noports" if drop_ports else ""))  # e.g. results/mlp

    summaries, rows = [], []
    for group in splits["holdouts"]:
        print(f"[{name}] running {group} ...")
        group_summaries, group_rows = run_group(df, splits, group, name, final=final, drop_ports=drop_ports)
        summaries.extend(group_summaries)
        rows.append(group_rows)

    summary_df = pd.DataFrame(summaries)
    rows_df = pd.concat(rows, ignore_index=True).assign(model=name)
    is_val = rows_df["split"] == "val"

    summary_df.to_csv(f"{prefix}_val_summary.csv", index=False)
    rows_df[is_val].to_csv(f"{prefix}_val_rows.csv", index=False)
    print(f"\n[{name}] VAL summary (seen attacks only):")
    print(summary_df[["group", "target_fpr", "false_alarm_rate", "seen_attack_recall", "roc_auc"]]
          .round(4).to_string(index=False))

    if final:
        final_df = rows_df[~is_val]
        final_df.to_csv(f"{prefix}_final_rows.csv", index=False)
        pred_cols = [pred_column(t) for t in TARGET_FPRS]
        flag_rates = final_df.groupby(["group", "split"])[pred_cols].mean().round(4)  # share of rows flagged
        flag_rates.to_csv(f"{prefix}_final_flag_rates.csv")
        print(f"\n[{name}] FINAL share of rows flagged (test_normal = false alarms, others = recall):")
        print(flag_rates.to_string())
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised models on all held-out groups.")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS), help="which models to run")
    parser.add_argument("--final", action="store_true", help="also score the test rows (final results only)")
    parser.add_argument("--drop-ports", action="store_true", help="remove id.orig_p / id.resp_p")
    args = parser.parse_args()

    df, _ = load_clean(DATA_PATH)
    splits = load_splits(SPLITS_PATH, df)
    RESULTS_DIR.mkdir(exist_ok=True)

    for name in args.models:
        run_model(df, splits, name, final=args.final, drop_ports=args.drop_ports)


if __name__ == "__main__":
    main()