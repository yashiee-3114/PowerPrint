from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLS = ["mean", "max", "std", "peak_to_mean", "kwh_est"]


@dataclass
class AnomalyDetectorBundle:
    model: IsolationForest
    ref_mean_p95: float
    ref_peak_p99: float


def fit_detector(train_windows: pd.DataFrame, contamination: float = 0.03, seed: int = 42) -> AnomalyDetectorBundle:
    """Fit Isolation Forest and reference rule thresholds on training windows only."""
    X_train = train_windows[FEATURE_COLS].to_numpy(dtype=np.float64)
    iso = IsolationForest(
        n_estimators=120,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X_train)

    ref_mean_p95 = float(np.percentile(train_windows["mean"], 95))
    ref_peak_p99 = float(np.percentile(train_windows["max"], 99))
    return AnomalyDetectorBundle(model=iso, ref_mean_p95=ref_mean_p95, ref_peak_p99=ref_peak_p99)


def score_windows(bundle: AnomalyDetectorBundle, windows: pd.DataFrame) -> pd.DataFrame:
    """Compute rule-based flags, Isolation Forest anomaly scores, and agreement metrics."""
    out = windows.copy()
    X = out[FEATURE_COLS].to_numpy(dtype=np.float64)

    # Higher score = more normal in sklearn decision_function; invert so higher = more anomalous
    raw_normality = bundle.model.decision_function(X)
    out["iforest_anomaly_score"] = np.round(-raw_normality, 4)
    out["iforest_flag"] = (bundle.model.predict(X) == -1).astype(int)

    out["rule_flag"] = (
        (out["mean"] > bundle.ref_mean_p95) | (out["max"] > bundle.ref_peak_p99)
    ).astype(int)
    out["ref_mean_p95"] = round(bundle.ref_mean_p95, 2)
    out["ref_peak_p99"] = round(bundle.ref_peak_p99, 2)
    return out