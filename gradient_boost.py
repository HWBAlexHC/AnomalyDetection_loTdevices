"""Gradient boosting classifier for the RT-IoT2022 unseen-attack experiments.

Fit on normal + seen-attack rows to predict is_attack; the held-out family is never in view["fit"].
Score = P(attack), so higher = more suspicious, the same direction as the Isolation Forest score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from data import IS_ATTACK
from features import build_preprocessor
from isolation_forest import choose_threshold, to_predictions  # Aaron's helpers, so we have one threshold rule for every model


def fit_model(
    df: pd.DataFrame, view: dict[str, np.ndarray], *, drop_ports: bool = False, random_state: int = 42
) -> Pipeline:
    """Fit one-hot encoding + gradient boosting on view["fit"] (normal + seen attacks)"""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(df, log_scale=False, drop_ports=drop_ports)),  # trees, so no scaling
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=300,             # max number of boosting rounds
                    early_stopping=True,      # stop once a held-back 10% of fit rows stops improving
                    class_weight="balanced",  # normal rows are the minority, so weight both classes equally
                    random_state=random_state,
                ),
            ),
        ]
    )
    fit = view["fit"]
    pipe.fit(df.iloc[fit], df[IS_ATTACK].to_numpy()[fit])
    return pipe


def attack_scores(pipe: Pipeline, df: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    """P(attack) for each row in positions; higher = more suspicious."""
    return pipe.predict_proba(df.iloc[positions])[:, 1]  # column 1 = the attack class


def val_summary(scores: np.ndarray, is_attack: np.ndarray, target_fpr: float) -> dict[str, float]:
    """Pick the cutoff that flags target_fpr of val normal rows, then report val metrics."""
    is_attack = np.asarray(is_attack, dtype=bool)
    threshold = choose_threshold(scores, is_attack, method="fpr", target_fpr=target_fpr)
    preds = to_predictions(scores, threshold)
    return {
        "threshold": threshold,
        "false_alarm_rate": float(preds[~is_attack].mean()),  # real rate; can drift from target if scores tie
        "seen_attack_recall": float(preds[is_attack].mean()),
        "roc_auc": float(roc_auc_score(is_attack, scores)),
        "pr_auc": float(average_precision_score(is_attack, scores)),
        "n_normal": int((~is_attack).sum()),
        "n_attack": int(is_attack.sum()),
    }
