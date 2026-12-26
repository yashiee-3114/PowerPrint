import argparse
import json

import joblib
import pandas as pd

from src.anomaly_detection.detector import fit_detector, score_windows
from src.anomaly_detection.features import build_anomaly_features
from src.config import CONFIG


def build_alerts_table(scored: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Format top flagged windows into auditable investigation signals."""
    flagged = scored[(scored["iforest_flag"] == 1) | (scored["rule_flag"] == 1)].copy()
    flagged = flagged.sort_values("iforest_anomaly_score", ascending=False).head(top_n)

    flagged["signal_type"] = "PROXY_INVESTIGATION_SIGNAL"
    flagged["evidence"] = flagged.apply(
        lambda r: (
            f"mean={r['mean']:.1f}W (ref p95={r['ref_mean_p95']:.1f}W), "
            f"max={r['max']:.1f}W (ref p99={r['ref_peak_p99']:.1f}W), "
            f"peak_to_mean={r['peak_to_mean']:.2f}"
        ),
        axis=1,
    )
    flagged["disclaimer"] = "Investigation signal only; not a confirmed fault or billing claim."
    return flagged[
        [
            "timestamp",
            "signal_type",
            "iforest_anomaly_score",
            "iforest_flag",
            "rule_flag",
            "kwh_est",
            "evidence",
            "disclaimer",
        ]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Isolation Forest + rule-based anomaly detection.")
    parser.add_argument("--house", type=str, default="CLEAN_House2")
    parser.add_argument("--window-hours", type=int, default=6)
    parser.add_argument("--contamination", type=float, default=0.03)
    args = parser.parse_args()

    split_dir = CONFIG.processed_data_dir / args.house
    train_df = pd.read_csv(split_dir / "train.csv", usecols=["timestamp", "Aggregate"])
    test_df = pd.read_csv(split_dir / "test.csv", usecols=["timestamp", "Aggregate"])

    train_win = build_anomaly_features(train_df, window_hours=args.window_hours)
    test_win = build_anomaly_features(test_df, window_hours=args.window_hours)

    bundle = fit_detector(train_win, contamination=args.contamination, seed=CONFIG.random_seed)
    scored = score_windows(bundle, test_win)
    alerts = build_alerts_table(scored)

    model_dir = CONFIG.saved_models_dir / "anomaly" / args.house
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_dir / "isoforest_bundle.joblib")

    results_dir = CONFIG.evaluation_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    alerts_path = results_dir / f"anomaly_alerts_{args.house}.csv"
    alerts.to_csv(alerts_path, index=False)

    both = int(((scored["iforest_flag"] == 1) & (scored["rule_flag"] == 1)).sum())
    summary = {
        "house": args.house,
        "window_hours": args.window_hours,
        "test_windows": len(scored),
        "iforest_flags": int(scored["iforest_flag"].sum()),
        "rule_flags": int(scored["rule_flag"].sum()),
        "overlap_flags": both,
        "label_note": "Unsupervised proxy evaluation; REFIT lacks confirmed fault labels.",
    }
    metrics_path = CONFIG.evaluation_dir / "metrics" / f"anomaly_{args.house}.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved alerts: {alerts_path}")


if __name__ == "__main__":
    main()