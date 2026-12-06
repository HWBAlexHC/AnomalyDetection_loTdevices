"""Isolation Forest anomaly detector for the RT-IoT2022 unseen-attack experiments.

The model is fit on normal traffic only, so that higher anomaly score = more suspicious
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
# roc_auc_score / average_precision_score = threshold-free "how well are rows ranked?" scores
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline

from data import IS_ATTACK
from features import build_preprocessor

def normal_fit_positions(df: pd.DataFrame, view: dict[str, np.ndarray]) -> np.ndarray:
    """Row positions of the normal (non-attack) rows inside view["fit"]."""
    fit = view["fit"] #an array of row posistions in the df
    attack_flags = df[IS_ATTACK].to_numpy()[fit] #converting is_attack column into a boolean numpy array, that lines up with fit
    normal = fit[~attack_flags] #flipping booleans first, then the mask keeps the posistions where the flipped value is truea
    if len(normal) == 0:
        raise ValueError("view['fit'] contains no normal rows")
    return normal


def build_pipeline(
    df: pd.DataFrame,
    *, #everything after this must be passed by name
    n_estimators: int = 200, #the number of random trees in the forest
    max_samples: int | str = "auto", #the number of rows per tree where autuo = min(256, n_rows)
    random_state: int = 42,
) -> Pipeline:
    """Unfitted pipeline: log1p + standardize + one-hot, then Isolation Forest."""
    return Pipeline(
        [
            ("prep", build_preprocessor(df, log_scale=True)),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators,
                    max_samples=max_samples,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def anomaly_scores(pipe: Pipeline, df: pd.DataFrame, posistions: np.ndarray) -> np.ndarray:
    """Anomaly score for each row in 'posistions,' where a higher score = more anamalous."""
    #Pipe.score_samples runs the rows through "prep" which is the same scaling learned during fit
    #Since sklean's convention is that higher score = more normal, we flip with the minus sign. 
    #As a result, we get one float per row, in the same order as poisitions.
    return -pipe.score_samples(df.iloc[posistions])

def choose_threshold(
    scores: np.ndarray,
    is_attack: np.ndarray, #true.salse for the same val rows, in the same order
    *, #everything after this must be passed by name
    method: str = "fpr", #main method will be to use false positive rate, with f1 as a backup
    target_fpr: float = 0.01, #We allow only 1% false-alarm rate on normal rows
) -> float:
    """Picking the cutoff on val rows, where a row is flagged when score >= threshold."""
    #ensuring that is_attack is numpy boolean array even if a plain list
    #was passed, so '~' and masking work below
    is_attack = np.asarray(is_attack, dtype=bool) 
    if len(scores) != len(is_attack):
        raise ValueError("scores and is_attack must have the same length")
    
    if method == "fpr":
        # boolean mask so we only keep the scores of normal val rows
        #the attack rows are ignored entirely, so this threshold uses no attack labels
        normal_scores = scores[~is_attack]
        if len(normal_scores) == 0:
            raise ValueError("method='fpr' needs at least one normal row")
        # Python allows chained comparisons: `0 < x < 1` means `0 < x && x < 1`.
        if not 0.0 < target_fpr < 1.0:
            raise ValueError("target_fpr must be between 0 and 1")
        # np.quantile(values, 0.99) = the 99th percentile: 99% of normal scores
        # are below it. Flagging scores at or above it flags about 1% of normals.
        # float(...) turns numpy's float type into a plain Python float.
        return float(np.quantile(normal_scores, 1.0 - target_fpr))

    if method == "f1":
        # F1 needs both classes. .all() = "every value True", .any() = "at least one True".
        if is_attack.all() or not is_attack.any():
            raise ValueError("method='f1' needs both normal and attack rows")
        # Returning 3 values = returning a tuple, unpacked into 3 variables.
        precision, recall, thresholds = precision_recall_curve(is_attack, scores)
        # precision and recall have one extra entry at the end. [:-1] = "everything except the last element" so
        # all three arrays line up.
        precision, recall = precision[:-1], recall[:-1]
        denom = precision + recall
        f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        # np.argmax = the position of the largest value. so we find the threshold with the best f1
        return float(thresholds[np.argmax(f1)])

    # Only reached if method was neither "fpr" nor "f1".
    # {method!r} prints the value with quotes
    raise ValueError(f"unknown method {method!r}; use 'fpr' or 'f1'")


def to_predictions(scores: np.ndarray, threshold: float) -> np.ndarray:
    """0/1 predictions: 1 = flagged as attack (score >= threshold)."""
    # `scores >= threshold` compares every element and returns a True/False array.
    # .astype(int) converts True -> 1, False -> 0 
    return (scores >= threshold).astype(int)

def val_summary(
    pipe: Pipeline,                 # an already-FITTED pipeline
    df: pd.DataFrame,
    view: dict[str, np.ndarray],
    *,
    method: str = "fpr",
    target_fpr: float = 0.01,
) -> dict[str, float]:              # returns a dict: metric name -> number
    """Choose the threshold on VAL rows and report how it does there."""
    val = view["val"]                                   # val row positions only
    scores = anomaly_scores(pipe, df, val)              # one score per val row
    is_attack = df[IS_ATTACK].to_numpy()[val]           # True/False per val row

    threshold = choose_threshold(scores, is_attack, method=method, target_fpr=target_fpr)
    preds = to_predictions(scores, threshold)           # 0/1 per val row

    # A dict literal: {key: value, ...}, like building a HashMap in one go.
    # float(...) / int(...) convert numpy number types into plain Python
    # numbers, so the dict prints cleanly and is easy to save later (e.g. as JSON).
    return {
        "threshold": threshold,
        # share of NORMAL val rows flagged (mean of 0/1 = fraction of 1s)
        "false_alarm_rate": float(preds[~is_attack].mean()),
        # share of (seen) ATTACK val rows caught
        "seen_attack_recall": float(preds[is_attack].mean()),
        # ROC-AUC: chance a random attack scores higher than a random normal row.
        # 1.0 = perfect ranking, 0.5 = coin flip. It ignores the threshold.
        "roc_auc": float(roc_auc_score(is_attack, scores)),
        # PR-AUC (average precision): ranking quality focused on the attacks.
        "pr_auc": float(average_precision_score(is_attack, scores)),
        # .sum() on a boolean array counts the Trues.
        "n_normal": int((~is_attack).sum()),
        "n_attack": int(is_attack.sum()),
    }


# A module-level constant: ALL_CAPS by convention (Python has no `final`).
# These are the three holdout_view sets that are for final results only.
FINAL_KEYS = ("unseen_attack", "test_normal", "test_seen_attack")


def final_scores(
    pipe: Pipeline,
    df: pd.DataFrame,
    view: dict[str, np.ndarray],
    threshold: float,               # must come from val_summary, never chosen on test
    *,
    final: bool = False,            # the lock: off unless you explicitly say final=True
) -> dict[str, dict[str, np.ndarray]]:
    """Scores and 0/1 predictions for the final-results rows. Locked unless final=True."""
    # The check comes FIRST, before any test row is read. If you forget the
    # flag, nothing about the test data is ever computed.
    if not final:
        raise RuntimeError(
            "final_scores touches test rows; call it with final=True only for final results"
        )

    results = {}                    # empty dict, filled in the loop
    for key in FINAL_KEYS:
        positions = view[key]
        scores = anomaly_scores(pipe, df, positions)
        # A dict inside a dict, like Map<String, Map<String, double[]>>.
        # "positions" is included so teammates can look up which rows (and
        # which attack family) each score belongs to.
        results[key] = {
            "positions": positions,
            "scores": scores,                                # raw: higher = more anomalous
            "predictions": to_predictions(scores, threshold), # 0/1 using the val threshold
        }
    return results


if __name__ == "__main__":
    from data import load_clean
    from splits import load_splits, holdout_view

    df, _ = load_clean("data/RT_IOT2022.csv") #reutrns a a tuple of (DataFrame, report), where we are only interested in the DataFrame
    splits = load_splits("splits/splits_seed42.json", df)
    view = holdout_view(df, splits, "ARP_poisioning", val_fold=0) #ARP_poisioning is the attack family we are holding out for training (used as the unseen attack set), and we are using fold 0 as the validation fold, and the model will train on the other four folds. 

    normal = normal_fit_positions(df, view)
    print(f"fit rows: {len(view['fit'])}, normal fit rows: {len(normal)}")

    pipe = build_pipeline(df)
    pipe.fit(df.iloc[normal]) #selects rows by integer posistion
    n_features = len(pipe.named_steps["prep"].get_feature_names_out()) #lists the columns the model actually sees
    print(f"fitted on {len(normal)} rows, {n_features} features after preprocessing")

    # --- val only: choose thresholds and summarize (no test rows touched) ---
    for method in ("fpr", "f1"):
        summary = val_summary(pipe, df, view, method=method)
        # summary['threshold'] = dict lookup inside an f-string. Note the
        # single quotes inside the double-quoted f-string.
        print(
            f"[{method}] threshold={summary['threshold']:.4f}  "
            f"false-alarm={summary['false_alarm_rate']:.2%}  "
            f"seen-attack recall={summary['seen_attack_recall']:.2%}"
        )
    # AUCs don't depend on the threshold, so print them once.
    # (`summary` still exists after the loop: Python loop variables aren't
    # scoped to the loop like they are in Java.)
    print(f"val ROC-AUC={summary['roc_auc']:.4f}  PR-AUC={summary['pr_auc']:.4f}  "
          f"({summary['n_normal']} normal, {summary['n_attack']} attack rows)")