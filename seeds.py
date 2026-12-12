"""Change the split seed and the model seed together.

    python seeds.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from combine import normal_rank
from data import IS_ATTACK, load_clean
from evaluation import FPR_BUDGET, threshold_at_fpr
import mlp
from gradient_boost import attack_scores, fit_model
from isolation_forest import anomaly_scores, build_pipeline, normal_fit_positions
from splits import holdout_view, make_splits

SEEDS = (42, 1, 2, 3, 4)


def fit_all(df, view, seed):
    gb = fit_model(df, view, random_state=seed)
    nn = mlp.fit_model(df, view, random_state=seed)  # the seed also sets the MLP's starting weights
    iso = build_pipeline(df, random_state=seed)
    iso.fit(df.iloc[normal_fit_positions(df, view)])
    return ((lambda idx: attack_scores(gb, df, idx)), (lambda idx: mlp.attack_scores(nn, df, idx)),
            (lambda idx: anomaly_scores(iso, df, idx)))


def main() -> None:
    df, _ = load_clean("data/RT_IOT2022.csv")
    attack = df[IS_ATTACK].to_numpy()
    rows = []
    for seed in SEEDS:
        splits = make_splits(df, seed=seed)
        for group in splits["holdouts"]:
            print(f"seed {seed}: {group} ...")
            view = holdout_view(df, splits, group, val_fold=0)
            val = view["val"]
            parts = {"normal": val[~attack[val]], "seen": val[attack[val]], "unseen": view["unseen_attack"]}
            gb, nn, iso = fit_all(df, view, seed)
            s_gb = {k: gb(i) for k, i in parts.items()}
            s_mlp = {k: nn(i) for k, i in parts.items()}
            s_if = {k: iso(i) for k, i in parts.items()}

            flags = {}
            for name, s in (("gradient_boosting", s_gb), ("mlp", s_mlp), ("isolation_forest", s_if)):
                thr = threshold_at_fpr(s["normal"], FPR_BUDGET)
                flags[name] = {k: s[k] > thr for k in parts}
            r_gb, r_if = normal_rank(s_gb["normal"]), normal_rank(s_if["normal"])
            comb = {k: np.maximum(r_gb(s_gb[k]), r_if(s_if[k])) for k in parts}
            thr = threshold_at_fpr(comb["normal"], FPR_BUDGET)
            flags["or_max"] = {k: comb[k] > thr for k in parts}

            for method, f in flags.items():
                rows.append({"seed": seed, "group": group, "method": method,
                             "false_alarm": f["normal"].mean(), "seen_recall": f["seen"].mean(),
                             "unseen_detection": f["unseen"].mean()})

    res = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/seeds.csv", index=False)
    pd.set_option("display.width", 220)
    order = ["gradient_boosting", "mlp", "isolation_forest", "or_max"]

    print("\n1. False alarms and seen recall, mean over seeds and groups")
    print(res.groupby("method")[["false_alarm", "seen_recall"]].mean().loc[order].round(4).to_string())

    g = res.groupby(["group", "method"])["unseen_detection"]
    table = (g.mean().round(3).astype(str) + " (" + g.std().round(3).astype(str) + "), "
             + g.min().round(2).astype(str) + "–" + g.max().round(2).astype(str))
    print("\n2. Unseen detection over 5 seeds: mean (sd), lowest–highest")
    print(table.unstack("method")[order].to_string())

    win = res.pivot_table(index=["seed", "group"], columns="method", values="unseen_detection")
    print("\n3. In how many of the 5 seeds does each method catch the most?")
    print(win[order].idxmax(axis=1).groupby(level="group").value_counts().unstack(fill_value=0).to_string())

    print("\n4. Seeds where Isolation Forest beats gradient boosting")
    print((win["isolation_forest"] > win["gradient_boosting"]).groupby(level="group").sum().to_string())

    print("\n5. Seeds where the MLP beats gradient boosting")
    print((win["mlp"] > win["gradient_boosting"]).groupby(level="group").sum().to_string())


if __name__ == "__main__":
    main()