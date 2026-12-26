import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import CONFIG

FEATURE_COLUMNS = [
    "agg_w",
    "agg_diff_1",
    "agg_roll_mean_5",
    "agg_roll_std_5",
    "agg_roll_max_5",
    "agg_roll_mean_15",
    "agg_roll_std_15",
    "agg_roll_min_15",
    "hour_sin",
    "hour_cos",
    "is_weekend",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct causal time-series features from a resampled DataFrame."""
    out = pd.DataFrame(index=df.index)
    agg = pd.to_numeric(df["Aggregate"], errors="coerce").fillna(0.0).astype(np.float32)

    out["agg_w"] = agg
    out["agg_diff_1"] = agg.diff().fillna(0.0).astype(np.float32)
    out["agg_roll_mean_5"] = agg.rolling(5, min_periods=1).mean().astype(np.float32)
    out["agg_roll_std_5"] = agg.rolling(5, min_periods=1).std().fillna(0.0).astype(np.float32)
    out["agg_roll_max_5"] = agg.rolling(5, min_periods=1).max().astype(np.float32)
    out["agg_roll_mean_15"] = agg.rolling(15, min_periods=1).mean().astype(np.float32)
    out["agg_roll_std_15"] = agg.rolling(15, min_periods=1).std().fillna(0.0).astype(np.float32)
    out["agg_roll_min_15"] = agg.rolling(15, min_periods=1).min().astype(np.float32)

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    hour = ts.dt.hour.fillna(0).astype(np.float32)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["is_weekend"] = (ts.dt.day_of_week >= 5).astype(np.float32)

    return out[FEATURE_COLUMNS]


def prepare_split_arrays(
    split_dir: Path,
    appliances: list[str],
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Load a split CSV, build causal features, and fit/apply StandardScaler safely."""
    train_check = split_dir / "train.csv"
    if not train_check.exists():
        raise FileNotFoundError(f"Expected split files in {split_dir}")

    def _load(name: str) -> pd.DataFrame:
        df = pd.read_csv(split_dir / name, low_memory=False)
        X = build_features(df)
        missing_apps = [c for c in appliances if c not in df.columns]
        if missing_apps:
            raise ValueError(f"Missing appliance columns in {name}: {missing_apps}")
        y = df[appliances].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)
        return X, y

    X_train, y_train = _load("train.csv")
    X_val, y_val = _load("val.csv")
    X_test, y_test = _load("test.csv")

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLUMNS)
    else:
        X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURE_COLUMNS)

    X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=FEATURE_COLUMNS)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLUMNS)

    out_dir = split_dir / "features"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train_scaled.to_parquet(out_dir / "X_train.parquet", index=False)
    X_val_scaled.to_parquet(out_dir / "X_val.parquet", index=False)
    X_test_scaled.to_parquet(out_dir / "X_test.parquet", index=False)
    y_train.to_parquet(out_dir / "y_train.parquet", index=False)
    y_val.to_parquet(out_dir / "y_val.parquet", index=False)
    y_test.to_parquet(out_dir / "y_test.parquet", index=False)

    joblib.dump(scaler, out_dir / "feature_scaler.joblib")
    return X_train_scaled, y_train, scaler


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free features for a processed split.")
    parser.add_argument("--house", type=str, default="CLEAN_House2", help="Folder under dataset/processed/.")
    args = parser.parse_args()

    split_dir = CONFIG.processed_data_dir / args.house
    meta_path = split_dir / "split_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"split_metadata.json not found in {split_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    appliances = meta["appliances"]

    prepare_split_arrays(split_dir, appliances=appliances, fit_scaler=True)
    print(f"Saved scaled features and scaler to: {split_dir / 'features'}")


if __name__ == "__main__":
    main()