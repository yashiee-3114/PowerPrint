import numpy as np
import pandas as pd
import pytest

from dashboard.app import validate_uploaded_csv
from src.features.feature_extraction import FEATURE_COLUMNS, build_features
from src.models.baseline import evaluate_predictions, threshold_baseline_predict
from src.preprocessing.split_data import chronological_split


def test_chronological_split_no_overlap() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=100, freq="1min"),
            "Aggregate": np.linspace(100, 500, 100),
        }
    )
    train_df, val_df, test_df = chronological_split(df, train_frac=0.7, val_frac=0.15)
    assert len(train_df) == 70
    assert len(val_df) == 15
    assert len(test_df) == 15
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()


def test_build_features_columns_and_finite() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=30, freq="1min"),
            "Aggregate": np.full(30, 350.0),
        }
    )
    feats = build_features(df)
    assert list(feats.columns) == FEATURE_COLUMNS
    assert len(feats) == 30
    assert np.isfinite(feats.to_numpy()).all()


def test_threshold_and_metrics_perfect_prediction() -> None:
    y = np.array([0.0, 10.0, 50.0, 100.0], dtype=np.float32)
    metrics = evaluate_predictions(y, y, sample_seconds=60.0, activity_threshold_w=20.0)
    assert metrics["mae_w"] == 0.0
    assert metrics["rmse_w"] == 0.0
    assert metrics["activity_f1"] == 1.0
    assert metrics["energy_err_pct"] == 0.0

    pred = threshold_baseline_predict(np.array([1000.0, -50.0]), ratio=0.1)
    assert pred[0] == pytest.approx(100.0)
    assert pred[1] == 0.0


def test_validate_uploaded_csv_cleans_and_warns() -> None:
    raw = pd.DataFrame(
        {
            "Timestamp": [
                "2026-01-01 08:00:00",
                "2026-01-01 08:00:00",  # duplicate
                "bad-timestamp",         # invalid
                "2026-01-01 08:01:00",
            ],
            "Aggregate": [500, 600, 100, -20],
        }
    )
    cleaned, warnings = validate_uploaded_csv(raw)
    assert len(cleaned) == 2
    assert cleaned["Aggregate"].min() >= 0.0
    assert len(warnings) >= 2


def test_validate_uploaded_csv_missing_aggregate_raises() -> None:
    bad = pd.DataFrame({"Timestamp": ["2026-01-01 08:00:00"], "WrongCol": [100]})
    with pytest.raises(ValueError):
        validate_uploaded_csv(bad)