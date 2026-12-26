
import joblib
import pandas as pd

from src.config import CONFIG
from src.features.feature_extraction import FEATURE_COLUMNS


def extract_rf_feature_importances(house: str = "CLEAN_House2") -> dict[str, list[dict[str, float | str]]]:
    """Extract ranked feature importances from saved Random Forest baseline models."""
    model_dir = CONFIG.saved_models_dir / "baseline" / house
    importances: dict[str, list[dict[str, float | str]]] = {}

    for path in sorted(model_dir.glob("rf_*.joblib")):
        app_name = path.stem.replace("rf_", "")
        model = joblib.load(path)
        scores = getattr(model, "feature_importances_", None)
        if scores is None or len(scores) != len(FEATURE_COLUMNS):
            continue

        ranked = sorted(
            (
                {"feature": feat, "importance": round(float(score), 4)}
                for feat, score in zip(FEATURE_COLUMNS, scores)
            ),
            key=lambda item: float(item["importance"]),
            reverse=True,
        )
        importances[app_name] = ranked

    return importances


def load_top_anomaly_evidence(house: str = "CLEAN_House2", limit: int = 10) -> list[dict]:
    """Load top investigation alerts with their supporting numerical evidence."""
    alerts_path = CONFIG.evaluation_dir / "results" / f"anomaly_alerts_{house}.csv"
    if not alerts_path.exists():
        return []

    df = pd.read_csv(alerts_path).head(limit)
    records: list[dict] = []
    for _, row in df.iterrows():
        records.append(
            {
                "timestamp": str(row["timestamp"]),
                "score": float(row["iforest_anomaly_score"]),
                "kwh_est": float(row["kwh_est"]),
                "evidence": str(row["evidence"]),
                "disclaimer": str(row["disclaimer"]),
            }
        )
    return records