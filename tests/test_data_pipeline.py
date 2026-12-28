import pandas as pd

from src.data.dataset import build_labeled_dataset, label_frame_features, split_matches
from src.data.features import build_frame_features


def test_build_frame_features_requires_tracking_columns():
    try:
        build_frame_features(pd.DataFrame({"frame": [0]}))
    except ValueError as exc:
        assert "missing required columns" in str(exc)
    else:
        raise AssertionError("Expected missing-column validation")


def test_labels_truth_interval_and_match_split():
    features = pd.DataFrame({
        "frame": [0, 1, 2],
        "time_s": [0.0, 1.0, 2.0],
        "ball_x": [0.0, 0.0, 0.0],
    })
    truth = pd.DataFrame({
        "type": ["shot", "attack"],
        "team": ["home", "away"],
        "start_s": [0.5, 3.0],
        "end_s": [1.5, 4.0],
        "status": ["confirmed", "confirmed"],
    })
    labeled = label_frame_features(features, truth, "test_match")
    assert labeled.loc[1, "is_event"] == 1
    assert labeled.loc[1, "event_type"] == "shot"
    assert labeled.loc[1, "event_team"] == "home"

    train_ids, test_ids = split_matches(test_match_fraction=0.2)
    assert set(train_ids).isdisjoint(test_ids)
    assert len(train_ids) + len(test_ids) >= 1
