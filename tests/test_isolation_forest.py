import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from isolation_forest import (
    anomaly_scores,
    build_pipeline,
    choose_threshold,
    final_scores,
    normal_fit_positions,
    to_predictions,
    val_summary,
)
# A helper function to create a toy DataFrame for testing purposes, so that the tests won't need the whole original csv
def make_toy_df():
    """6 rows: positions 0, 2, 4 are normal; 1, 3, 5 are attacks."""
    return pd.DataFrame(
        {
            "duration": [1.0, 50.0, 2.0, 60.0, 3.0, 70.0],
            "bytes": [10, 9000, 12, 8000, 11, 7000],
            "proto": ["tcp", "udp", "tcp", "udp", "tcp", "icmp"],
            "service": ["mqtt", "none", "http", "none", "mqtt", "none"],
            "Attack_type": ["MQTT_Publish", "ARP_poisioning", "Thing_Speak",
                            "ARP_poisioning", "Wipro_bulb", "DOS_SYN_Hping"],
            "is_attack": [False, True, False, True, False, True],
        }
    )


def test_normal_fit_positions_keeps_only_normal_fit_rows():
    df = make_toy_df()
    #making the fit view include rows 0-3, but validation view includes rows 4 and 5
    view = {"fit": np.array([0, 1, 2, 3]), "val": np.array([4, 5])}
    result = normal_fit_positions(df, view)
    #The normal rows in fit are 0 and 2, since row 4 is normal but is in val it must be exluded
    #Comparing to a numpy array with == makes it an array of true/false 
    assert result.tolist() == [0, 2]


def test_normal_fit_positions_raises_when_no_normals():
    df = make_toy_df()
    view = {"fit": np.array([1, 3, 5])} ##attack rows only
    #This will pass only if the function raises a value error
    with pytest.raises(ValueError):
        normal_fit_positions(df, view)


def test_build_pipeline_steps_and_params():
    pipe = build_pipeline(make_toy_df(), n_estimators=50, random_state=7)
    #iterating a dict to get the keys, thus giving us a list of step names
    assert list(pipe.named_steps) == ["prep", "iforest"]
    forest = pipe.named_steps["iforest"]
    assert isinstance(forest, IsolationForest)
    #checking to make sure that our arguments were actually passed through to the model
    assert forest.n_estimators == 50
    assert forest.random_state == 7


def test_pipeline_never_uses_label_columns():
    df = make_toy_df()
    pipe = build_pipeline(df, n_estimators=10) #building the pipeline with 10 trees for the test
    pipe.fit(df.iloc[[0, 2, 4]]) #fitting the pipeline on the 3 normal rows only
    names = pipe.named_steps["prep"].get_feature_names_out() #the names the preprocessor outputs, so what the model actually sees
    assert not any("Attack_type" in n or "is_attack" in n for n in names) #ensuring neither label column appears in the features to prevent data leakage

def make_cluster_df(n_normal=300, seed=0):
    """n_normal similar rows plus one extreme outlier as the last row."""
    rng = np.random.default_rng(seed)
    # rng.normal(mean, std, count) draws random numbers around the mean.
    # .clip(0) replaces any negative value with 0 (real features are never negative).
    # np.append(..., x) adds one more value at the end: the outlier.
    duration = np.append(rng.normal(10, 1, n_normal).clip(0), 1e6)
    nbytes = np.append(rng.normal(500, 20, n_normal).clip(0), 1e9)
    n = n_normal + 1
    return pd.DataFrame(
        {
            "duration": duration,
            "bytes": nbytes,
            # ["tcp"] * n = a list of n copies of "tcp" (list repetition).
            "proto": ["tcp"] * n,
            "service": ["mqtt"] * n,
            # `+` joins two lists: 300 normal labels, then one attack label.
            "Attack_type": ["MQTT_Publish"] * n_normal + ["DOS_SYN_Hping"],
            "is_attack": [False] * n_normal + [True],
        }
    )


def test_anomaly_scores_outlier_scores_highest():
    df = make_cluster_df()
    pipe = build_pipeline(df, n_estimators=50)
    # df.iloc[:-1] = every row except the last, so we fit without the outlier.
    pipe.fit(df.iloc[:-1])
    # np.arange(n) = [0, 1, ..., n-1], so score every row
    scores = anomaly_scores(pipe, df, np.arange(len(df)))
    assert len(scores) == len(df)
    # scores[-1] = the last element which is the outlier
    # The outlier must score above 95% of the normal rows. 
    assert scores[-1] > np.quantile(scores[:-1], 0.95)


def test_fpr_threshold_flags_about_target_share_of_normals():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 1000) # 1000 random scores between 0 and 1
    is_attack = np.zeros(1000, dtype=bool) # all False = all normal
    threshold = choose_threshold(scores, is_attack, method="fpr", target_fpr=0.05)
    flagged_rate = to_predictions(scores, threshold).mean()
    # About 5% should be flagged, allow +/- 1% because it is random data.
    assert abs(flagged_rate - 0.05) <= 0.01


def test_fpr_threshold_ignores_attack_rows():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 50.0, 60.0])
    is_attack = np.array([False, False, False, False, True, True])
    threshold = choose_threshold(scores, is_attack, method="fpr", target_fpr=0.25)
    # If the attack scores (50, 60) were wrongly included, the threshold would
    # be pulled far above 0.4. thus using normals only, it must stay below 0.4.
    assert threshold < 0.4


def test_f1_threshold_separates_clean_data():
    # Attacks clearly score higher, so the best-F1 cutoff should split them perfectly.
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    is_attack = np.array([False, False, False, True, True])
    threshold = choose_threshold(scores, is_attack, method="f1")
    assert to_predictions(scores, threshold).tolist() == [0, 0, 0, 1, 1]


def test_choose_threshold_rejects_unknown_method():
    with pytest.raises(ValueError):
        choose_threshold(np.array([0.1, 0.2]), np.array([False, True]), method="magic")


def test_to_predictions_uses_greater_or_equal():
    # A score exactly equal to the threshold (0.5) counts as flagged.
    preds = to_predictions(np.array([0.1, 0.5, 0.9]), 0.5)
    assert preds.tolist() == [0, 1, 1]

def test_val_summary_reports_val_rows_only():
    df = make_cluster_df()          # 300 normal rows + 1 outlier attack (row 300)
    # Fake view: first 200 rows are fit, the remaining 101 are val.
    # np.arange(200, 301) = [200, 201, ..., 300] (end is exclusive, like Java loops).
    view = {"fit": np.arange(0, 200), "val": np.arange(200, 301)}
    pipe = build_pipeline(df, n_estimators=50)
    pipe.fit(df.iloc[view["fit"]])
    summary = val_summary(pipe, df, view)
    # val has 100 normal rows (200-299) and the 1 outlier: proves it counted val only.
    assert summary["n_normal"] == 100
    assert summary["n_attack"] == 1
    assert 0.0 <= summary["false_alarm_rate"] <= 1.0
    # The outlier should rank above nearly all normal rows.
    assert summary["roc_auc"] > 0.9


def test_final_scores_locked_by_default():
    # Deliberately passes junk (None, empty dict). If the lock check were not
    # the very first thing, the function would crash with a DIFFERENT error
    # while trying to use None. Getting RuntimeError proves the lock runs first.
    with pytest.raises(RuntimeError):
        final_scores(None, None, {}, 0.5)


def test_final_scores_returns_all_three_sets_when_unlocked():
    df = make_cluster_df()
    view = {
        "unseen_attack": np.array([300]),
        "test_normal": np.array([250, 251, 252]),
        "test_seen_attack": np.array([300]),
    }
    pipe = build_pipeline(df, n_estimators=50)
    pipe.fit(df.iloc[:200])         # [:200] = the first 200 rows
    results = final_scores(pipe, df, view, threshold=0.5, final=True)
    # set(dict) = the set of its keys; order doesn't matter in a set.
    assert set(results) == {"unseen_attack", "test_normal", "test_seen_attack"}
    # .items() gives (key, value) pairs, like Map.entrySet().
    for key, part in results.items():
        assert len(part["scores"]) == len(view[key])
        # `<=` between sets means "is a subset of": every prediction is 0 or 1.
        assert set(part["predictions"].tolist()) <= {0, 1}