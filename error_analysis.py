"""Error analysis: where do the models fail at the 1% budget, and why?

    python error_analysis.py

"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import IS_ATTACK, LABEL, load_clean
from evaluation import threshold_at_fpr
from splits import holdout_view, load_splits
from run_evaluation import gboost_scorer, iforest_scorer, mlp_scorer


KEY_COLS = ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot",
            "fwd_pkts_payload.avg", "flow_pkts_per_sec", "id.resp_p"]


def flagged_normals_by_family(df, splits, fit_scorer, group, folds=range(5), fpr=0.01):
    """For each normal family: how many validation rows, how many flagged."""
    attack = df[IS_ATTACK].to_numpy()
    fam = df[LABEL].to_numpy()
    total: dict[str, list[int]] = {}
    for fold in folds:
        v = holdout_view(df, splits, group, fold)
        score = fit_scorer(df, v)
        vn = v["val"][~attack[v["val"]]]
        s = score(vn)
        flagged = s > threshold_at_fpr(s, fpr)
        for f in sorted(set(fam[vn])):
            m = fam[vn] == f
            t = total.setdefault(f, [0, 0])
            t[0] += int(m.sum())
            t[1] += int((flagged & m).sum())
    out = pd.DataFrame(total, index=["normal_rows", "flagged"]).T
    out["flag_rate"] = (out["flagged"] / out["normal_rows"]).round(3)
    return out


def score_percentiles(df, splits, fit_scorer, group, fold=0, fpr=0.01):
    """Where do normal flows, known attacks and the held-out family score,
    compared with the cutoff? Returns (table, cutoff)."""
    attack = df[IS_ATTACK].to_numpy()
    fam = df[LABEL].to_numpy()
    v = holdout_view(df, splits, group, fold)
    score = fit_scorer(df, v)
    val = v["val"]
    vn, va = val[~attack[val]], val[attack[val]]
    thr = threshold_at_fpr(score(vn), fpr)
    groups = [("normal (val)", vn)]
    groups += [(f, va[fam[va] == f]) for f in sorted(set(fam[va]))]
    groups += [(f"{group} (held out)", v["unseen_attack"])]
    rows = []
    for name, idx in groups:
        s = score(idx)
        p5, med, p95 = np.percentile(s, [5, 50, 95])
        rows.append((name, len(idx), p5, med, p95, float((s > thr).mean())))
    t = pd.DataFrame(rows, columns=["group", "n", "p5", "median", "p95", "share_above_cutoff"])
    return t.round(3), thr


def caught_vs_missed(df, splits, fit_scorer, group, fold=0, fpr=0.01):
    """Typical feature values of caught vs missed held-out flows, next to normal."""
    attack = df[IS_ATTACK].to_numpy()
    v = holdout_view(df, splits, group, fold)
    score = fit_scorer(df, v)
    vn = v["val"][~attack[v["val"]]]
    thr = threshold_at_fpr(score(vn), fpr)
    u = v["unseen_attack"]
    caught = score(u) > thr
    medians = pd.DataFrame({
        "caught": df.loc[u[caught], KEY_COLS].median(),
        "missed": df.loc[u[~caught], KEY_COLS].median(),
        "normal (val)": df.loc[vn, KEY_COLS].median(),
    }).round(4).T
    shares = {}
    for col in ("proto", "service"):
        for label, idx in (("caught", u[caught]), ("missed", u[~caught]), ("normal", vn)):
            shares[(col, label)] = df.loc[idx, col].value_counts(normalize=True).round(2).head(3).to_dict()
    return caught.mean(), thr, medians, shares


def lookalike_counts(df):
    """Rows per family shaped like one empty or non-empty one-way UDP packet."""
    shape = (df.proto == "udp") & (df.fwd_pkts_tot == 1) & (df.bwd_pkts_tot == 0)
    empty = shape & (df["fwd_pkts_payload.avg"] == 0)
    t = pd.DataFrame({
        "rows": df[LABEL].value_counts(),
        "1-packet one-way UDP": df[shape].groupby(LABEL).size(),
        "...with empty payload": df[empty].groupby(LABEL).size(),
    }).fillna(0).astype(int)
    return t[t.iloc[:, 1:].sum(axis=1) > 0]


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    df, _ = load_clean("data/RT_IOT2022.csv")
    splits = load_splits("splits/splits_seed42.json", df)

    print("A1. Isolation Forest (ARP held out): normal flows flagged at the 1% cutoff, all 5 folds")
    print(flagged_normals_by_family(df, splits, iforest_scorer, "ARP_poisioning").to_string())

    t, thr = score_percentiles(df, splits, iforest_scorer, "ARP_poisioning")
    print(f"\nA2. Isolation Forest score percentiles, fold 0 (cutoff {thr:.3f})")
    print(t.to_string(index=False))

    supervised = (("Gradient boosting", gboost_scorer), ("MLP", mlp_scorer))
    for letter, (held_out, group) in (("B", ("UDP scan", "NMAP_UDP_SCAN")), ("C", ("ARP", "ARP_poisioning"))):
        for model, scorer in supervised:  # same table for both supervised models, so misses can be compared
            share, thr, medians, shares = caught_vs_missed(df, splits, scorer, group)
            print(f"\n{letter}. {model}, {held_out} held out: fold 0, cutoff {thr:.4f}, caught {share:.3f}")
            print(medians.to_string())
            for (col, label), d in shares.items():
                print(f"  {col} ({label}): {d}")

    print("\nD. One-way single-packet UDP flows by family")
    print(lookalike_counts(df).to_string())


if __name__ == "__main__":
    main()