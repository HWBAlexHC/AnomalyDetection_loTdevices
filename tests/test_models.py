"""Tests for the evaluation helpers, the held-out splits, gradient boosting, the MLP,
the two baselines and the combined detector.

Uses a small synthetic table with every family in it, so these tests run without
the real dataset:  python -m pytest tests/test_models.py
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import gradient_boost
import mlp
from baselines import logistic_scorer, tree_scorer, zscore_scorer
from combine import normal_rank
from data import IS_ATTACK, LABEL, NMAP_FAMILIES, NORMAL_FAMILIES
from evaluation import auc_normal_vs_attack, detection_rate, threshold_at_fpr
from splits import holdout_view, make_splits

ATTACKS = ("ARP_poisioning", "DDOS_Slowloris", "DOS_SYN_Hping", "Metasploit_Brute_Force_SSH", *NMAP_FAMILIES)


def make_toy_df(rows_per_family: int = 40, seed: int = 0) -> pd.DataFrame:
    """Every family, with normal flows small and slow and attack flows large and fast."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, fam in enumerate(NORMAL_FAMILIES + ATTACKS):
        attack = fam not in NORMAL_FAMILIES
        n = rows_per_family
        parts.append(pd.DataFrame({
            "flow_duration": rng.uniform(0.0, 0.01, n) if attack else rng.uniform(0.5, 2.0, n),
            "fwd_pkts_tot": rng.integers(50, 100, n) + i if attack else rng.integers(3, 10, n),
            "bwd_pkts_tot": rng.integers(0, 2, n) if attack else rng.integers(3, 8, n),
            "id.orig_p": rng.integers(1024, 65535, n),
            "id.resp_p": rng.integers(1, 1024, n),
            "proto": rng.choice(["tcp", "udp"], n),
            "service": rng.choice(["none", "dns"], n) if attack else rng.choice(["mqtt", "http"], n),
            LABEL: fam,
            IS_ATTACK: attack,
        }))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def toy():
    df = make_toy_df()
    return df, make_splits(df, seed=0)


# ---------- evaluation helpers (hand-checked numbers) ----------

def test_threshold_flags_one_percent_of_0_to_99():
    scores = np.arange(100, dtype=float)
    thr = threshold_at_fpr(scores, 0.01)
    assert thr == pytest.approx(98.01)
    assert detection_rate(scores, thr) == pytest.approx(0.01)  # only the 99 is above it


def test_detection_rate_counts_scores_strictly_above_cutoff():
    assert detection_rate([1.0, 2.0, 3.0, 4.0], 2.5) == 0.5
    assert detection_rate([1.0, 2.0, 3.0, 4.0], 4.0) == 0.0


def test_auc_perfect_and_reversed():
    assert auc_normal_vs_attack([0, 1, 2], [3, 4]) == 1.0
    assert auc_normal_vs_attack([3, 4], [0, 1, 2]) == 0.0


def test_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        threshold_at_fpr([], 0.01)
    with pytest.raises(ValueError):
        threshold_at_fpr([1.0, 2.0], 1.5)


# ---------- held-out splits ----------

@pytest.mark.parametrize("group", ["ARP_poisioning", "NMAP_ALL", "NMAP_UDP_SCAN"])
def test_held_out_family_never_in_fit_val_or_seen_test(toy, group):
    df, splits = toy
    view = holdout_view(df, splits, group, val_fold=0)
    fam = df[LABEL].to_numpy()
    held = set(splits["holdouts"][group])
    for key in ("fit", "val", "test_seen_attack"):
        assert not held & set(fam[view[key]]), key
    assert set(view["unseen_attack"]) == set(np.flatnonzero(np.isin(fam, list(held))))
    assert not set(view["fit"]) & set(view["val"])
    assert not set(splits["test_idx"]) & (set(view["fit"]) | set(view["val"]))


# ---------- gradient boosting and MLP ----------

@pytest.fixture
def record_pipeline_fit(monkeypatch):
    """Record which df rows each Pipeline.fit call was given."""
    seen = []
    original = Pipeline.fit

    def spy(self, X, y=None, **kw):
        seen.append(set(X.index))
        return original(self, X, y, **kw)

    monkeypatch.setattr(Pipeline, "fit", spy)
    return seen


@pytest.mark.parametrize("model", [gradient_boost, mlp], ids=["gradient_boosting", "mlp"])
def test_supervised_model_fits_on_fit_rows_only(toy, model, record_pipeline_fit):
    df, splits = toy
    view = holdout_view(df, splits, "ARP_poisioning", val_fold=0)
    model.fit_model(df, view)
    assert record_pipeline_fit == [set(view["fit"])]  # no val, test or held-out rows


@pytest.mark.parametrize("model", [gradient_boost, mlp], ids=["gradient_boosting", "mlp"])
def test_supervised_scores_are_probabilities_and_rank_attacks_higher(toy, model):
    df, splits = toy
    view = holdout_view(df, splits, "ARP_poisioning", val_fold=0)
    pipe = model.fit_model(df, view)
    val = view["val"]
    scores = model.attack_scores(pipe, df, val)
    assert scores.shape == (len(val),)
    assert ((scores >= 0) & (scores <= 1)).all()
    attack = df[IS_ATTACK].to_numpy()[val]
    assert auc_normal_vs_attack(scores[~attack], scores[attack]) > 0.9


# ---------- baselines ----------

def test_tree_baseline_scores_are_probabilities(toy):
    df, splits = toy
    view = holdout_view(df, splits, "DDOS_Slowloris", val_fold=0)
    scores = tree_scorer(df, view)(view["val"])
    assert ((scores >= 0) & (scores <= 1)).all()


def test_logistic_baseline_fits_on_fit_rows_and_scores_probabilities(toy, record_pipeline_fit):
    df, splits = toy
    view = holdout_view(df, splits, "DDOS_Slowloris", val_fold=0)
    scores = logistic_scorer(df, view)(view["val"])
    assert record_pipeline_fit == [set(view["fit"])]
    assert ((scores >= 0) & (scores <= 1)).all()


def test_zscore_baseline_fits_on_normal_fit_rows_only(toy, monkeypatch):
    df, splits = toy
    view = holdout_view(df, splits, "DDOS_Slowloris", val_fold=0)
    seen = []
    original = ColumnTransformer.fit

    def spy(self, X, y=None, **kw):
        seen.append(set(X.index))
        return original(self, X, y, **kw)

    monkeypatch.setattr(ColumnTransformer, "fit", spy)
    zscore_scorer(df, view)
    attack = df[IS_ATTACK].to_numpy()
    assert seen == [set(view["fit"][~attack[view["fit"]]])]


# ---------- combined detector ----------

def test_normal_rank_is_share_of_normal_scores_below():
    rank = normal_rank(np.array([1.0, 2.0, 3.0, 4.0]))
    assert rank(np.array([0.0, 2.5, 5.0])).tolist() == [0.0, 0.5, 1.0]


def test_combined_cutoff_flags_one_percent_and_keeps_either_models_catch():
    rng = np.random.default_rng(0)
    normal_a, normal_b = rng.normal(size=2000), rng.normal(size=2000)
    r_a, r_b = normal_rank(normal_a), normal_rank(normal_b)
    combined_normal = np.maximum(r_a(normal_a), r_b(normal_b))
    thr = threshold_at_fpr(combined_normal, 0.01)
    assert 0.005 <= detection_rate(combined_normal, thr) <= 0.01
    # an attack that only model A finds suspicious, and one only model B does
    only_a = np.maximum(r_a(np.array([10.0])), r_b(np.array([0.0])))
    only_b = np.maximum(r_a(np.array([0.0])), r_b(np.array([10.0])))
    assert detection_rate(only_a, thr) == 1.0
    assert detection_rate(only_b, thr) == 1.0
