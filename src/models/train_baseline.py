import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src.config import CONFIG
from src.models.baseline import (
    evaluate_predictions,
    make_random_forest,
    threshold_baseline_predict,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate baseline NILM models.")
    parser.add_argument("--house", type=str, default="CLEAN_House2")
    parser.add_argument("--max-train-rows", type=int, default=200_000, help="Cap for RAM-safe local training.")
    parser.add_argument("--n-estimators", type=int, default=60)
    parser.add_argument("--max-depth", type=int, default=14)
    args = parser.parse_args()

    feat_dir = CONFIG.processed_data_dir / args.house / "features"
    X_train = pd.read_parquet(feat_dir / "X_train.parquet")
    y_train = pd.read_parquet(feat_dir / "y_train.parquet")
    X_val = pd.read_parquet(feat_dir / "X_val.parquet")
    y_val = pd.read_parquet(feat_dir / "y_val.parquet")
    X_test = pd.read_parquet(feat_dir / "X_test.parquet")
    y_test = pd.read_parquet(feat_dir / "y_test.parquet")

    # Load raw Aggregate watts from splits for threshold comparison
    split_dir = CONFIG.processed_data_dir / args.house
    agg_val = pd.read_csv(split_dir / "val.csv", usecols=["Aggregate"])["Aggregate"].to_numpy(dtype=np.float32)
    agg_test = pd.read_csv(split_dir / "test.csv", usecols=["Aggregate"])["Aggregate"].to_numpy(dtype=np.float32)

    if len(X_train) > args.max_train_rows:
        # Take the most recent contiguous slice up to cap (keeps chronological order intact)
        X_train_fit = X_train.iloc[-args.max_train_rows :].copy()
        y_train_fit = y_train.iloc[-args.max_train_rows :].copy()
    else:
        X_train_fit = X_train
        y_train_fit = y_train

    model_out = CONFIG.saved_models_dir / "baseline" / args.house
    model_out.mkdir(parents=True, exist_ok=True)
    metrics_out = CONFIG.evaluation_dir / "metrics"
    metrics_out.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = {}
    for app in y_train.columns:
        rf = make_random_forest(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=CONFIG.random_seed,
        )
        rf.fit(X_train_fit, y_train_fit[app].to_numpy(dtype=np.float32))
        joblib.dump(rf, model_out / f"rf_{app}.joblib")

        val_pred_rf = rf.predict(X_val)
        test_pred_rf = rf.predict(X_test)

        val_pred_thr = threshold_baseline_predict(agg_val)
        test_pred_thr = threshold_baseline_predict(agg_test)

        results[app] = {
            "val_threshold": evaluate_predictions(y_val[app].to_numpy(), val_pred_thr),
            "val_rf": evaluate_predictions(y_val[app].to_numpy(), val_pred_rf),
            "test_threshold": evaluate_predictions(y_test[app].to_numpy(), test_pred_thr),
            "test_rf": evaluate_predictions(y_test[app].to_numpy(), test_pred_rf),
        }
        print(f"[{app}] test_rf={results[app]['test_rf']}")

    report_path = metrics_out / f"baseline_{args.house}.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics to: {report_path}")


if __name__ == "__main__":
    main()