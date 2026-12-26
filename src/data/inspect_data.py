import argparse
from pathlib import Path

import pandas as pd

from src.config import CONFIG
from src.data.load_data import load_refit_csv


def summarize_dataset(df: pd.DataFrame, source_name: str) -> dict:
    """Compute basic shape, missingness, and sampling-interval diagnostics."""
    valid_ts = df["timestamp"].dropna().sort_values()
    deltas = valid_ts.diff().dt.total_seconds().dropna()

    numeric_cols = [c for c in df.columns if c != "timestamp"]
    missing_pct = (df[numeric_cols].isna().mean() * 100).round(2).to_dict()

    return {
        "file": source_name,
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "invalid_timestamps": int(df["timestamp"].isna().sum()),
        "duplicate_timestamps": int(df["timestamp"].duplicated().sum()),
        "start_time": str(valid_ts.min()) if not valid_ts.empty else None,
        "end_time": str(valid_ts.max()) if not valid_ts.empty else None,
        "median_interval_sec": float(deltas.median()) if not deltas.empty else None,
        "missing_pct": missing_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a REFIT CSV file.")
    parser.add_argument(
        "--file",
        type=Path,
        required=True,
        help="CSV filename inside dataset/raw/ or full path.",
    )
    args = parser.parse_args()

    target = args.file if args.file.is_absolute() else CONFIG.raw_data_dir / args.file
    df = load_refit_csv(target)
    summary = summarize_dataset(df, target.name)

    print("=== REFIT Inspection Summary ===")
    for key, value in summary.items():
        if key == "missing_pct":
            print("missing_pct:")
            for col, pct in value.items():
                print(f"  {col}: {pct}%")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()