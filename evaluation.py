""" Turns modeel scores into the numbers we need to report

Every model gives each row a score, and a 
    higher score means more suspicious. 
Basically this files decides if each row is an attack or normal. 

"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

FPR_BUDGET = 0.01


def threshold_at_fpr(val_normal_scores, fpr: float = FPR_BUDGET) -> float:
    """
    Cutoff that flags about `fpr` of normal validation rows. If many rows share the same score, slightly fewer than `fpr` get flagged.
    """
    scores = np.asarray(val_normal_scores, dtype=float)
    if scores.size == 0:
        raise ValueError("need at least one normal validation score")
    if not 0 < fpr < 1:
        raise ValueError("fpr must be between 0 and 1")
    return float(np.quantile(scores, 1 - fpr))

def flagged(scores, threshold: float) -> np.ndarray:
    """True where a row's score is above the cutoff."""
    return np.asarray(scores, dtype=float) > threshold


def false_alarm_rate(normal_scores, threshold: float) -> float:
    """Share of NORMAL rows that get flagged."""
    return float(flagged(normal_scores, threshold).mean())


def detection_rate(attack_scores, threshold: float) -> float:
    """Share of ATTACK rows that get flagged (recall)."""
    return float(flagged(attack_scores, threshold).mean())


def per_family_detection(attack_scores, families, threshold: float) -> dict[str, float]:
    """Detection rate for each attack family separately."""
    scores = np.asarray(attack_scores, dtype=float)
    fams = np.asarray(families)
    return {f: detection_rate(scores[fams == f], threshold) for f in sorted(set(fams))}


def auc_normal_vs_attack(normal_scores, attack_scores) -> float:
    """ROC-AUC: chance a random attack scores higher than a random normal row.
    1.0 = always, 0.5 = no better than guessing. Needs no cutoff.
    """
    normal = np.asarray(normal_scores, dtype=float)
    attack = np.asarray(attack_scores, dtype=float)
    y = np.r_[np.zeros(len(normal)), np.ones(len(attack))]
    return float(roc_auc_score(y, np.r_[normal, attack]))


def evaluate_unseen(val_normal_scores, unseen_scores, fpr: float = FPR_BUDGET) -> dict:
    """Headline numbers for one model on one held-out family group."""
    thr = threshold_at_fpr(val_normal_scores, fpr)
    return {
        "fpr_budget": fpr,
        "threshold": thr,
        "n_val_normal": int(len(val_normal_scores)),
        "n_unseen": int(len(unseen_scores)),
        "unseen_detection_rate": detection_rate(unseen_scores, thr),
        "unseen_auc": auc_normal_vs_attack(val_normal_scores, unseen_scores),
    }