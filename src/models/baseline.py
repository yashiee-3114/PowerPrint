import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import f1_score, mean_absolute_error, root_mean_squared_error


def threshold_baseline_predict(agg_watts: np.ndarray, ratio: float = 0.08) -> np.ndarray:
    """Simple proportional baseline estimating appliance power from aggregate watts."""
    return np.clip(agg_watts * ratio, 0.0, None).astype(np.float32)


def make_random_forest(
    n_estimators: int = 60,
    max_depth: int = 14,
    min_samples_leaf: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestRegressor:
    """Create a laptop-friendly Random Forest regressor for single-appliance NILM."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_seconds: float = 60.0,
    activity_threshold_w: float = 20.0,
) -> dict[str, float]:
    """Compute MAE, RMSE, activity F1, and relative energy error (%)."""
    y_true_c = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    y_pred_c = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    mae = float(mean_absolute_error(y_true_c, y_pred_c))
    rmse = float(root_mean_squared_error(y_true_c, y_pred_c))

    true_active = (y_true_c > activity_threshold_w).astype(int)
    pred_active = (y_pred_c > activity_threshold_w).astype(int)
    f1 = float(f1_score(true_active, pred_active, zero_division=0))

    kwh_true = float((y_true_c.sum() * sample_seconds) / 3_600_000.0)
    kwh_pred = float((y_pred_c.sum() * sample_seconds) / 3_600_000.0)
    energy_err_pct = float(((kwh_pred - kwh_true) / max(kwh_true, 1e-6)) * 100.0)

    return {
        "mae_w": round(mae, 3),
        "rmse_w": round(rmse, 3),
        "activity_f1": round(f1, 4),
        "kwh_true": round(kwh_true, 3),
        "kwh_pred": round(kwh_pred, 3),
        "energy_err_pct": round(energy_err_pct, 2),
    }