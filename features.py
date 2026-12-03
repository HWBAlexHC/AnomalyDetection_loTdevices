"""Preprocessing pipelines. Always fit on training rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data import PORT_COLUMNS, feature_columns


def build_preprocessor(df: pd.DataFrame, *, log_scale: bool, drop_ports: bool = False) -> ColumnTransformer:
    """Column transformer for the flow features.

    log_scale=False: one-hot for proto/service, numbers passed through (trees).
    log_scale=True:  numbers go through log1p then StandardScaler (MLP,
                     autoencoder, Isolation Forest). All numeric columns are
                     non-negative, so log1p is safe.
    drop_ports=True: remove both port columns (shortcut-feature ablation).
    """
    nums, cats = feature_columns(df)
    if drop_ports:
        nums = [c for c in nums if c not in PORT_COLUMNS]
    if log_scale:
        num_step = Pipeline(
            [
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
    else:
        num_step = "passthrough"
    return ColumnTransformer(
        [
            ("num", num_step, nums),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ]
    )
