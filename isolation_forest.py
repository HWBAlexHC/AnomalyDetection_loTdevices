"""Isolation Forest anomaly detector for the RT-IoT2022 unseen-attack experiments.

The model is fit on normal traffic only, so that higher anomaly score = more suspicious
"""

from __future__ import annotations

import numpy as numpy
import pandas as pandas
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