"""Baseline detectors"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data import IS_ATTACK
from features import build_preprocessor


def tree_scorer(df, view, max_depth: int = 3):
    """Supervised baseline: ONE small decision tree (at most 3 questions deep)."""
    fit = view["fit"]
    pipe = Pipeline([
        ("prep", build_preprocessor(df, log_scale=False)),
        ("tree", DecisionTreeClassifier(max_depth=max_depth, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(df.iloc[fit], df[IS_ATTACK].to_numpy()[fit])
    return lambda idx: pipe.predict_proba(df.iloc[idx])[:, 1]  # P(attack)


def logistic_scorer(df, view):
    """Supervised baseline for the MLP: logistic regression, which works like a neural net"""
    fit = view["fit"]
    pipe = Pipeline([
        ("prep", build_preprocessor(df, log_scale=True)),  # same scaled inputs as the MLP
        # no class_weight, to match the MLP: the only difference left is the hidden layers
        ("logreg", LogisticRegression(max_iter=1000)),
    ])
    pipe.fit(df.iloc[fit], df[IS_ATTACK].to_numpy()[fit])
    return lambda idx: pipe.predict_proba(df.iloc[idx])[:, 1]  # P(attack)


def zscore_scorer(df, view):
    """Normal-only baseline: how far is a flow from normal on its most extreme feature?"""
    attack = df[IS_ATTACK].to_numpy()
    normal = view["fit"][~attack[view["fit"]]]          # normal fit rows only, like Isolation Forest
    prep = build_preprocessor(df, log_scale=True).fit(df.iloc[normal])
    # After log1p + scaling, normal flows average 0 with spread 1 on each numeric feature,
    # so |value| = how many standard deviations from normal. Takes the largest one.
    return lambda idx: np.abs(prep.transform(df.iloc[idx])).max(axis=1)
