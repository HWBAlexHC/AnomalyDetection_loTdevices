"""MLP classifier for the RT-IoT2022 unseen-attack experiments.

Same interface as gradient_boost.py: fit on normal + seen-attack rows to predict is_attack.
Score = P(attack), so higher = more suspicious, the same direction as the other models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from data import IS_ATTACK
from features import build_preprocessor
from gradient_boost import attack_scores, val_summary  # model-agnostic, so both models share them

__all__ = ["fit_model", "attack_scores", "val_summary"]


DEFAULTS = {
    "hidden_layer_sizes": (64, 32),  # two hidden layers: 64 neurons, then 32
    "alpha": 1e-4,                   # small L2 penalty against overfitting
}


def fit_model(
    df: pd.DataFrame,
    view: dict[str, np.ndarray],
    *,
    drop_ports: bool = False,
    random_state: int = 42,
    **params,  # overrides DEFAULTS, e.g. alpha=1e-3 (used by tune_mlp.py)
) -> Pipeline:
    """Fit log1p + standardize + one-hot, then an MLP, on view["fit"] (normal + seen attacks)."""
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(df, log_scale=True, drop_ports=drop_ports)),  # neural nets need scaled inputs
            (
                "clf",
                MLPClassifier(
                    early_stopping=True,  # stop once a held-back 10% of fit rows stops improving
                    max_iter=200,         # max passes over the fit rows
                    random_state=random_state,
                    **{**DEFAULTS, **params},
                ),
            ),
        ]
    )
    # no class_weight option here; the 1% cutoff on normal val rows handles the imbalance
    fit = view["fit"]
    pipe.fit(df.iloc[fit], df[IS_ATTACK].to_numpy()[fit])
    return pipe