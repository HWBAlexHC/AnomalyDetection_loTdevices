"""Checks for run_evaluation.py using fake models whose results we know.

Run from the main folder:  python -m pytest test_run_evaluation.py
"""
from pathlib import Path

import numpy as np
import pytest

from data import IS_ATTACK, load_clean
from run_evaluation import run
from splits import load_splits

DATA = Path("data/RT_IOT2022.csv")
SPLITS = Path("splits/splits_seed42.json")

pytestmark = pytest.mark.skipif(not (DATA.exists() and SPLITS.exists()), reason="data or splits missing")


@pytest.fixture(scope="module")
def setup():
    df, _ = load_clean(DATA)
    return df, load_splits(SPLITS, df)


def perfect_model(df, view):
    """Scores every attack 1 and every normal row 0."""
    attack = df[IS_ATTACK].to_numpy().astype(float)
    return lambda idx: attack[idx]


def random_model(df, view):
    rng = np.random.default_rng(0)
    return lambda idx: rng.random(len(idx))


def test_perfect_model_scores_perfectly(setup):
    df, splits = setup
    res = run(df, splits, {"perfect": perfect_model}, holdouts=["ARP_poisioning"], folds=[0])
    assert (res["detection"] == 1.0).all()
    assert (res["auc"] == 1.0).all()


def test_random_model_is_near_chance(setup):
    df, splits = setup
    res = run(df, splits, {"random": random_model}, holdouts=["DOS_SYN_Hping"], folds=[0])
    assert abs(res["auc"].iloc[0] - 0.5) < 0.05
    assert res["detection"].iloc[0] < 0.1  # about the 1% budget


def test_test_split_rows_are_never_scored(setup):
    df, splits = setup
    test_rows = set(splits["test_idx"])
    seen = []

    def spy_model(df, view):
        def score(idx):
            seen.extend(np.asarray(idx).tolist())
            return np.zeros(len(idx))
        return score

    run(df, splits, {"spy": spy_model}, holdouts=["NMAP_ALL"], folds=[0])
    scored_test_rows = [i for i in seen if i in test_rows]
    # held-out-family rows may sit in the test split, but no NORMAL or
    # known-attack test row may be scored
    fam_rows = set(np.flatnonzero(df["Attack_type"].str.startswith("NMAP")))
    assert all(i in fam_rows for i in scored_test_rows)


def test_family_breakdown_for_group_with_several_families(setup):
    df, splits = setup
    res = run(df, splits, {"perfect": perfect_model}, holdouts=["NMAP_ALL"], folds=[0])
    assert set(res["family"]) == {"ALL", *splits["holdouts"]["NMAP_ALL"]}
