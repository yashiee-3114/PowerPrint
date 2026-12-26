from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_data import find_timestamp_column


def clean_refit_chunked(
    csv_path: Path,
    appliance_cols: list[str],
    rule: str = "60s",
    max_power_w: float = 25000.0,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Clean, drop flagged Issues rows, clip extreme spikes, and resample to a uniform grid."""
    required_cols = ["Aggregate"] + appliance_cols
    bucket_frames: list[pd.DataFrame] = []

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        ts_col = find_timestamp_column(chunk)
        chunk = chunk.rename(columns={ts_col: "timestamp"})
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce")
        chunk = chunk.dropna(subset=["timestamp"])

        if "Issues" in chunk.columns:
            issues = pd.to_numeric(chunk["Issues"], errors="coerce").fillna(0)
            chunk = chunk[issues == 0]

        present = [c for c in required_cols if c in chunk.columns]
        if "Aggregate" not in present:
            raise ValueError(f"Missing Aggregate column in {csv_path.name}")

        numeric_df = chunk[present].apply(pd.to_numeric, errors="coerce")
        numeric_df = numeric_df.clip(lower=0.0, upper=max_power_w)
        numeric_df["timestamp"] = chunk["timestamp"].values

        numeric_df = numeric_df.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        numeric_df = numeric_df.set_index("timestamp")

        # Bucket-mean inside each chunk first to keep memory bounded before final resample
        resampled = numeric_df.resample(rule).mean(numeric_only=True)
        bucket_frames.append(resampled)

    if not bucket_frames:
        return pd.DataFrame()

    combined = pd.concat(bucket_frames)
    combined = combined.groupby(level=0).mean(numeric_only=True).sort_index()

    full_idx = pd.date_range(start=combined.index.min(), end=combined.index.max(), freq=rule)
    aligned = combined.reindex(full_idx)
    aligned.index.name = "timestamp"

    # Interpolate short gaps (up to 5 steps) in Aggregate; zero-fill appliance gaps conservatively
    aligned["Aggregate"] = aligned["Aggregate"].interpolate(method="time", limit=5).fillna(0.0)
    for col in appliance_cols:
        if col in aligned.columns:
            aligned[col] = aligned[col].fillna(0.0)

    aligned = aligned.reset_index()
    aligned["timestamp"] = aligned["timestamp"].astype(str)
    return aligned.replace([np.inf, -np.inf], 0.0)