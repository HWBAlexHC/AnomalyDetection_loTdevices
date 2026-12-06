"""Isolation Forest anomaly detector for the RT-IoT2022 unseen-attack experiments.

The model is fit on normal traffic only, so that higher anomaly score = more suspicious
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve #used by the f1 threshold method
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

from data import IS_ATTACK
from features import build_preprocessor

def normal_fit_positions(df: pd.DataFrame, view: dict[str, np.ndarray]) -> np.ndarray:
    """Row positions of the normal (non-attack) rows inside view["fit"]."""
    fit = view["fit"] #an array of row posistions in the df
    attack_flags = df[IS_ATTACK].to_numpy()[fit] #converting is_attack column into a boolean numpy array, that lines up with fit
    normal = fit[~attack_flags] #keeping the fit posistions whose row is not an attack, and flipping every boolean value in the array if it is true of false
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



if __name__ == "__main__":
    from data import load_clean
    from splits import load_splits, holdout_view

    df, _ = load_clean("data/RT_IOT2022.csv") #reutrns a a tuple of (DataFrame, report), where we are only interested in the DataFrame
    splits = load_splits("splits/splits_seed42.json", df)
    view = holdout_view(df, splits, "ARP_poisioning", val_fold=0) #ARP_poisioning is the attack family we are holding out for testing, and we are using the first fold of the validation set for the training model

    normal = normal_fit_positions(df, view)
    print(f"fit rows: {len(view['fit'])}, normal fit rows: {len(normal)}")

    pipe = build_pipeline(df)
    pipe.fit(df.iloc[normal]) #selects rows by integer posistion
    n_features = len(pipe.named_steps["prep"].get_feature_names_out()) #lists the columns the model actually sees
    print(f"fitted on {len(normal)} rows, {n_features} features after preprocessing")

    #scoring the val rows and choose thresholds
    val = view["val"]# row positions of val
    val_scores = anomaly_scores(pipe, df, val)# one score per val row
    val_is_attack = df["is_attack"].to_numpy()[val]# True/False per val row

    # A for-each loop over a tuple of two strings .
    for method in ("fpr", "f1"):
        threshold = choose_threshold(val_scores, val_is_attack, method=method)
        preds = to_predictions(val_scores, threshold)   # 0/1 per val row

        # preds[~val_is_attack] = predictions for normal rows only 
        # The mean of 0/1 values = the fraction of 1s, so this is the share of
        # normal rows wrongly flagged.
        false_alarm_rate = preds[~val_is_attack].mean()
        # Same idea for attack rows: the share of seen attacks that were caught.
        seen_attack_recall = preds[val_is_attack].mean()
        print(
            f"[{method}] threshold={threshold:.4f}  "
            f"val false-alarm rate={false_alarm_rate:.2%}  "
            f"val seen-attack recall={seen_attack_recall:.2%}"
        )