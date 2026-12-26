import pandas as pd


def build_anomaly_features(df: pd.DataFrame, freq_minutes: int = 1, window_hours: int = 6) -> pd.DataFrame:
    """Aggregate minute-level power into fixed operational windows for anomaly scoring."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")

    rule = f"{max(1, window_hours)}h"
    agg = pd.to_numeric(work["Aggregate"], errors="coerce").fillna(0.0)
    buckets = agg.resample(rule).agg(["mean", "max", "std", "count"]).dropna(subset=["mean"])
    buckets["std"] = buckets["std"].fillna(0.0)
    buckets["peak_to_mean"] = buckets["max"] / (buckets["mean"] + 1.0)
    buckets["kwh_est"] = (buckets["mean"] * (window_hours * 60.0 * 60.0)) / 3_600_000.0
    buckets = buckets.reset_index()
    buckets["hour"] = buckets["timestamp"].dt.hour
    return buckets[["timestamp", "mean", "max", "std", "peak_to_mean", "kwh_est", "hour"]]