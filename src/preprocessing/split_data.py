import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import CONFIG
from src.preprocessing.clean_data import clean_refit_chunked


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-sorted DataFrame chronologically with zero overlap."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and chronologically split a REFIT CSV.")
    parser.add_argument("--file", type=Path, required=True, help="CSV file in dataset/raw/ or full path.")
    parser.add_argument(
        "--appliances",
        nargs="+",
        default=["Appliance1", "Appliance2", "Appliance3", "Appliance8"],
        help="Target appliance columns (verify mapping against REFIT metadata).",
    )
    parser.add_argument("--rule", type=str, default="60s", help="Resample interval (e.g., 60s or 8s).")
    args = parser.parse_args()

    target = args.file if args.file.is_absolute() else CONFIG.raw_data_dir / args.file
    cleaned = clean_refit_chunked(target, appliance_cols=args.appliances, rule=args.rule)

    train_df, val_df, test_df = chronological_split(cleaned)

    out_dir = CONFIG.processed_data_dir / target.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(out_dir / "train.csv", index=False)
    val_df.to_csv(out_dir / "val.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    meta = {
        "source_file": target.name,
        "resample_rule": args.rule,
        "appliances": args.appliances,
        "total_rows": len(cleaned),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "split_strategy": "chronological_70_15_15_no_overlap",
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()