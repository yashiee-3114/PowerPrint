import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG
from src.data.load_data import find_timestamp_column


def compute_channel_stats(csv_path: Path, chunksize: int = 250_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream a REFIT CSV in chunks to compute channel stats and a small sample."""
    app_cols = [f"Appliance{i}" for i in range(1, 10)]
    target_cols = ["Aggregate"] + [c for c in app_cols]

    total_rows = 0
    sums = None
    sq_sums = None
    mins = None
    maxs = None
    active_gt_20 = None
    issues_nonzero = 0
    sample_chunks = []
    sample_rows_kept = 0
    max_sample_rows = 50_000

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        ts_col = find_timestamp_column(chunk)
        chunk = chunk.rename(columns={ts_col: "timestamp"})

        present_targets = [c for c in target_cols if c in chunk.columns]
        values = chunk[present_targets].apply(pd.to_numeric, errors="coerce")

        if sums is None:
            sums = values.sum(axis=0, skipna=True).astype(np.float64)
            sq_sums = (values.pow(2)).sum(axis=0, skipna=True).astype(np.float64)
            mins = values.min(axis=0, skipna=True).astype(np.float64)
            maxs = values.max(axis=0, skipna=True).astype(np.float64)
            active_gt_20 = (values > 20.0).sum(axis=0).astype(np.int64)
        else:
            sums += values.sum(axis=0, skipna=True).astype(np.float64)
            sq_sums += (values.pow(2)).sum(axis=0, skipna=True).astype(np.float64)
            mins = np.minimum(mins, values.min(axis=0, skipna=True).astype(np.float64))
            maxs = np.maximum(maxs, values.max(axis=0, skipna=True).astype(np.float64))
            active_gt_20 += (values > 20.0).sum(axis=0).astype(np.int64)

        if "Issues" in chunk.columns:
            issues_num = pd.to_numeric(chunk["Issues"], errors="coerce").fillna(0)
            issues_nonzero += int((issues_num != 0).sum())

        total_rows += len(chunk)

        if sample_rows_kept < max_sample_rows:
            take = min(max_sample_rows - sample_rows_kept, len(chunk))
            keep_cols = ["timestamp"] + present_targets + (["Issues"] if "Issues" in chunk.columns else [])
            sample_chunks.append(chunk[keep_cols].iloc[:take].copy())
            sample_rows_kept += take

    mean = sums / max(total_rows, 1)
    variance = np.maximum((sq_sums / max(total_rows, 1)) - np.square(mean), 0.0)
    std = np.sqrt(variance)
    active_pct = (active_gt_20 / max(total_rows, 1)) * 100.0

    stats_df = pd.DataFrame(
        {
            "channel": sums.index,
            "min_w": mins.values,
            "max_w": maxs.values,
            "mean_w": mean.values,
            "std_w": std.values,
            "active_gt_20w_pct": np.round(active_pct.values, 2),
        }
    )
    sample_df = pd.concat(sample_chunks, ignore_index=True) if sample_chunks else pd.DataFrame()
    sample_df.attrs["total_rows"] = total_rows
    sample_df.attrs["issues_nonzero"] = issues_nonzero
    return stats_df, sample_df


def save_plots(sample_df: pd.DataFrame, prefix: str, out_dir: Path) -> None:
    """Save aggregate vs. appliance overview and top-channel comparison plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.to_datetime(sample_df["timestamp"], errors="coerce")

    # Plot 1: Aggregate power over sample slice
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(ts, sample_df["Aggregate"], linewidth=0.7, color="#0284c7")
    ax.set_title(f"{prefix} — Aggregate Power Sample")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Power (W)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_aggregate_sample.png", dpi=140)
    plt.close(fig)

    # Plot 2: Top 4 active appliance channels by mean power in sample
    app_cols = [c for c in sample_df.columns if c.startswith("Appliance")]
    top_cols = sample_df[app_cols].mean().sort_values(ascending=False).head(4).index.tolist()

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for col in top_cols:
        ax.plot(ts, sample_df[col], linewidth=0.8, label=col)
    ax.set_title(f"{prefix} — Top 4 Appliance Channels (Sample)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Power (W)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_top_appliances_sample.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore REFIT channels and save plots/sample.")
    parser.add_argument("--file", type=Path, required=True, help="CSV file in dataset/raw/ or full path.")
    parser.add_argument("--chunksize", type=int, default=250_000, help="Rows per streaming chunk.")
    args = parser.parse_args()

    target = args.file if args.file.is_absolute() else CONFIG.raw_data_dir / args.file
    stats_df, sample_df = compute_channel_stats(target, chunksize=args.chunksize)

    prefix = target.stem
    sample_path = CONFIG.sample_data_dir / f"{prefix}_sample_50k.csv"
    CONFIG.sample_data_dir.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(sample_path, index=False)

    figures_dir = CONFIG.reports_dir / "figures"
    save_plots(sample_df, prefix, figures_dir)

    print(f"=== {prefix} Channel Summary (rows={sample_df.attrs['total_rows']}, issues_nonzero={sample_df.attrs['issues_nonzero']}) ===")
    print(stats_df.to_string(index=False))
    print(f"Saved sample: {sample_path}")
    print(f"Saved plots in: {figures_dir}")


if __name__ == "__main__":
    main()