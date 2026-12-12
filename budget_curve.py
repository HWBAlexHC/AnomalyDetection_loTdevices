"""How detection, recall and precision change with the false-alarm budget.

    python budget_curve.py             # all models, all groups, 5 folds
    python budget_curve.py --folds 1   # quick check on fold 0

Budgets are judged on validation set  only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import IS_ATTACK, load_clean
from evaluation import detection_rate, threshold_at_fpr
from run_evaluation import MODELS
from splits import holdout_view, load_splits

BUDGETS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10)
PREVALENCES = (0.01, 0.001)   # ASSUMED share of real traffic that is attack: 1 in 100, 1 in 1,000
STYLE = {  # each model drawn next to its own baseline: same colour, baseline dashed
    "gradient_boosting": ("#2166ac", "-"), "baseline_tree": ("#2166ac", "--"),
    "mlp": ("#7b3294", "-"), "baseline_logistic": ("#7b3294", "--"),
    "isolation_forest": ("#d6604d", "-"), "baseline_zscore": ("#d6604d", "--"),
}
NAMES = {"DDOS_Slowloris": "Slowloris", "DOS_SYN_Hping": "SYN flood", "ARP_poisioning": "ARP poisoning",
         "NMAP_ALL": "All Nmap scans", "NMAP_UDP_SCAN": "UDP scan alone"}


def curve(df, splits, models, folds) -> pd.DataFrame:
    attack = df[IS_ATTACK].to_numpy()
    rows = []
    for group in splits["holdouts"]:
        for fold in folds:
            view = holdout_view(df, splits, group, val_fold=fold)
            val = view["val"]
            vn, vs, un = val[~attack[val]], val[attack[val]], view["unseen_attack"]
            for name, fit_scorer in models.items():
                score = fit_scorer(df, view)            # fit once, reuse for every budget
                s_n, s_s, s_u = score(vn), score(vs), score(un)
                for b in BUDGETS:
                    thr = threshold_at_fpr(s_n, b)
                    rows.append({"group": group, "fold": fold, "model": name, "budget": b,
                                 "false_alarm": detection_rate(s_n, thr),
                                 "seen_recall": detection_rate(s_s, thr),
                                 "unseen_detection": detection_rate(s_u, thr)})
    return pd.DataFrame(rows)


def add_precision(res: pd.DataFrame) -> pd.DataFrame:
    for p in PREVALENCES:
        tp = res["seen_recall"] * p                      # real attacks flagged, per flow
        fp = res["false_alarm"] * (1 - p)                # normal flows flagged, per flow
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = res["seen_recall"]
        res[f"precision@{p:g}"] = prec
        res[f"alerts_per_10k@{p:g}"] = 10_000 * (tp + fp)
        res[f"f1@{p:g}"] = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return res


def choose_budgets(res: pd.DataFrame) -> pd.DataFrame:
    """Per model and assumed attack rate: the budget with the best mean F1 on SEEN attacks."""
    out = []
    for p in PREVALENCES:
        f1 = res.groupby(["model", "budget"])[f"f1@{p:g}"].mean()
        for model in res["model"].unique():
            best = f1[model].idxmax()
            unseen = (res[(res.model == model) & (res.budget == best)]
                      .groupby("group")["unseen_detection"].mean())
            out.append({"model": model, "attack_rate": p, "chosen_budget": best,
                        "seen_f1": round(f1[model][best], 3), **unseen.round(3).to_dict()})
    return pd.DataFrame(out)


def plot(res: pd.DataFrame, out: str) -> None:
    m = res.groupby(["group", "model", "budget"])["unseen_detection"].mean().reset_index()
    groups = list(NAMES)
    fig, axes = plt.subplots(1, len(groups), figsize=(15, 3.9), dpi=200, sharey=True)
    for ax, g in zip(axes, groups):
        for model, (color, ls) in STYLE.items():
            d = m[(m.group == g) & (m.model == model)]
            if len(d):
                ax.plot(d["budget"], d["unseen_detection"], ls, color=color, lw=1.8, marker="o", ms=3.5,
                        label=model.replace("_", " "))
        ax.axvline(0.01, color="#999999", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([f"{b:.1%}" for b in BUDGETS], rotation=45, fontsize=7)
        ax.set_title(NAMES[g], fontsize=9)
        ax.grid(axis="y", color="#e6e6e6")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Unseen attack detected")
    axes[0].set_ylim(-0.02, 1.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle("Unseen detection vs false-alarm budget (validation, mean of 5 folds; dotted line = 1%). "
                 "The baseline tree's real false-alarm rate is about half its budget because many flows tie.",
                 x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=None, help="use only the first N folds")
    ap.add_argument("--out", default="results/budget_curve.csv")
    args = ap.parse_args()

    df, _ = load_clean("data/RT_IOT2022.csv")
    splits = load_splits("splits/splits_seed42.json", df)
    folds = range(splits["n_folds"] if args.folds is None else args.folds)
    res = add_precision(curve(df, splits, MODELS, folds))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    cols = ["false_alarm", "seen_recall"] + [c for c in res.columns if c.startswith(("precision@", "alerts_per_10k@"))]
    print("1. Seen attacks (validation), mean over groups and folds")
    print(res.groupby(["model", "budget"])[cols].mean().round(3).to_string())

    print("\n2. Unseen detection by budget (mean over folds)")
    print(res.pivot_table(index=["model", "group"], columns="budget", values="unseen_detection").round(3).to_string())

    print("\n3. Budget chosen by best F1 on SEEN attacks, and what it does on UNSEEN ones")
    print(choose_budgets(res).to_string(index=False))

    plot(res, "results/budget_curve.png")
    print("\nsaved", args.out, "and results/budget_curve.png")


if __name__ == "__main__":
    main()