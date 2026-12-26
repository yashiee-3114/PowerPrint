import argparse
import json

from src.config import CONFIG
from src.explainability.evidence import (
    extract_rf_feature_importances,
    load_top_anomaly_evidence,
)

LIMITATIONS = [
    "Predictions are estimates, not direct sub-metered billing or certified safety readings.",
    "REFIT reflects UK households; Indian hostel/home generalization requires separate validation.",
    "Anomaly alerts are unsupervised proxy investigation signals, not confirmed appliance faults.",
    "RF feature importances explain tree baselines only and are not applied to 1D CNN outputs.",
]


def build_report_bundle(house: str = "CLEAN_House2") -> dict:
    """Assemble RF feature evidence, top anomaly alerts, and documented limitations."""
    metrics_dir = CONFIG.evaluation_dir / "metrics"
    bundle = {
        "house": house,
        "rf_feature_importances": extract_rf_feature_importances(house=house),
        "top_anomaly_alerts": load_top_anomaly_evidence(house=house, limit=10),
        "metrics_present": sorted(p.name for p in metrics_dir.glob(f"*_{house}.json")),
        "limitations": LIMITATIONS,
    }
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate explainability and evidence bundle.")
    parser.add_argument("--house", type=str, default="CLEAN_House2")
    args = parser.parse_args()

    bundle = build_report_bundle(house=args.house)
    out_dir = CONFIG.evaluation_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"explainability_{args.house}.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print(f"Saved explainability bundle: {out_path}")
    for app, items in bundle["rf_feature_importances"].items():
        top3 = ", ".join(f"{x['feature']} ({x['importance']})" for x in items[:3])
        print(f"  [{app}] top3={top3}")


if __name__ == "__main__":
    main()