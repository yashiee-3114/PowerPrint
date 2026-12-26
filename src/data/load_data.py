from pathlib import Path

import pandas as pd


def find_timestamp_column(df: pd.DataFrame) -> str:
    """Locate the timestamp column in a REFIT or uploaded CSV DataFrame."""
    candidates = ["Time", "Timestamp", "timestamp", "time", "DateTime", "datetime"]
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"No timestamp column found. Columns: {list(df.columns)}")


def load_refit_csv(csv_path: Path) -> pd.DataFrame:
    """Load a REFIT household CSV file and parse its timestamp column."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got: {csv_path.name}")

    df = pd.read_csv(csv_path, low_memory=False)
    ts_col = find_timestamp_column(df)
    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    df = df.rename(columns={ts_col: "timestamp"})
    return df