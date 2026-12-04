import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest

from isolation_forest import build_pipeline, normal_fit_positions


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