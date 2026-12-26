import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CONFIG
from src.data.load_data import find_timestamp_column
from src.features.feature_extraction import FEATURE_COLUMNS, build_features

st.set_page_config(
    page_title="PowerPrint — NILM & Energy Waste Detective",
    page_icon="⚡",
    layout="wide",
)

THEME_CSS = """
<style>
    .stApp { background-color: #0b1320; color: #e6eef8; }
    .disclaimer-box {
        background: #132238;
        border-left: 4px solid #22d3ee;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


def validate_uploaded_csv(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate timestamp, aggregate power column, types, duplicates, and value bounds."""
    warnings: list[str] = []
    work = df.copy()

    ts_col = find_timestamp_column(work)
    work["timestamp"] = pd.to_datetime(work[ts_col], errors="coerce")
    invalid_ts = int(work["timestamp"].isna().sum())
    if invalid_ts > 0:
        warnings.append(f"Dropped {invalid_ts} rows with invalid timestamps.")
        work = work.dropna(subset=["timestamp"])

    agg_candidates = ["Aggregate", "aggregate", "Aggregate Power (W)", "power_w", "Power"]
    agg_col = next((c for c in agg_candidates if c in work.columns), None)
    if agg_col is None:
        raise ValueError(f"Missing aggregate power column. Found: {list(work.columns)}")

    work["Aggregate"] = pd.to_numeric(work[agg_col], errors="coerce")
    na_agg = int(work["Aggregate"].isna().sum())
    if na_agg > 0:
        warnings.append(f"Filled {na_agg} non-numeric/missing Aggregate values with 0.0.")
        work["Aggregate"] = work["Aggregate"].fillna(0.0)

    dupes = int(work["timestamp"].duplicated().sum())
    if dupes > 0:
        warnings.append(f"Removed {dupes} duplicate timestamps.")
        work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    else:
        work = work.sort_values("timestamp")

    neg_count = int((work["Aggregate"] < 0).sum())
    high_count = int((work["Aggregate"] > 30000).sum())
    if neg_count > 0:
        warnings.append(f"Clamped {neg_count} negative Aggregate readings to 0 W.")
    if high_count > 0:
        warnings.append(f"Clamped {high_count} readings > 30,000 W (check units: kW vs W).")
    work["Aggregate"] = work["Aggregate"].clip(lower=0.0, upper=30000.0)

    return work.reset_index(drop=True), warnings


@st.cache_resource
def load_rf_models(house: str) -> dict[str, object]:
    model_dir = CONFIG.saved_models_dir / "baseline" / house
    models = {}
    for p in sorted(model_dir.glob("rf_*.joblib")):
        models[p.stem.replace("rf_", "")] = joblib.load(p)
    return models


@st.cache_resource
def load_scaler(house: str):
    scaler_path = CONFIG.processed_data_dir / house / "features" / "feature_scaler.joblib"
    return joblib.load(scaler_path) if scaler_path.exists() else None


def load_json_safe(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    st.title("PowerPrint — Invisible Energy Detective")
    st.markdown(
        '<div class="disclaimer-box">Educational NILM prototype (₹0 local-first). '
        "Estimates are approximations, anomaly flags are investigation signals—not certified billing or fault diagnostics.</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Controls")
        house = st.selectbox("Reference House Artifacts", ["CLEAN_House2"], index=0)
        tariff_inr = st.number_input("Tariff (₹ / kWh, optional)", min_value=0.0, max_value=30.0, value=7.5, step=0.5)
        uploaded = st.file_uploader("Upload CSV (timestamp + Aggregate)", type=["csv"])

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded, low_memory=False)
        source_label = uploaded.name
    else:
        default_path = CONFIG.processed_data_dir / house / "test.csv"
        if not default_path.exists():
            st.error(f"Default split not found at {default_path}. Upload a CSV to proceed.")
            return
        raw_df = pd.read_csv(default_path, usecols=["timestamp", "Aggregate"], low_memory=False).tail(15_000)
        source_label = f"{house} test tail (15,000 rows)"

    try:
        df, warnings = validate_uploaded_csv(raw_df)
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"CSV Validation Failed: {exc}")
        return

    for w in warnings:
        st.warning(w)

    # Estimate interval seconds safely
    diffs = df["timestamp"].diff().dt.total_seconds().dropna()
    step_sec = float(diffs.median()) if not diffs.empty and diffs.median() > 0 else 60.0
    total_kwh = float((df["Aggregate"].sum() * step_sec) / 3_600_000.0)

    # Run saved Random Forest disaggregation if available
    scaler = load_scaler(house)
    rf_models = load_rf_models(house)
    pred_df = pd.DataFrame({"timestamp": df["timestamp"], "Aggregate_W": df["Aggregate"]})

    appliance_kwh: dict[str, float] = {}
    if scaler is not None and rf_models:
        X_feat = build_features(df)
        X_scaled = pd.DataFrame(scaler.transform(X_feat), columns=FEATURE_COLUMNS)
        for app_name, model in rf_models.items():
            preds = np.clip(model.predict(X_scaled), 0.0, None)
            pred_df[f"{app_name}_W"] = preds
            appliance_kwh[app_name] = float((preds.sum() * step_sec) / 3_600_000.0)

    tabs = st.tabs(
        [
            "Overview & Upload",
            "Appliance Disaggregation",
            "Anomaly Alerts",
            "Explainable Evidence",
            "Metrics & Limitations",
        ]
    )

    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Source", source_label)
        c2.metric("Rows", f"{len(df):,}")
        c3.metric("Estimated Total Energy", f"{total_kwh:.2f} kWh")
        c4.metric("Est. Cost (if tariff)", f"₹{total_kwh * tariff_inr:.2f}")

        fig = px.line(pred_df, x="timestamp", y="Aggregate_W", title="Aggregate Power Signal (W)")
        st.plotly_chart(fig, use_container_width=True)

        csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Analysis CSV", data=csv_bytes, file_name=f"powerprint_{house}_report.csv", mime="text/csv")

    with tabs[1]:
        if not appliance_kwh:
            st.info("No saved Random Forest models or scaler found for disaggregation.")
        else:
            summary_rows = [
                {
                    "Channel (verify REFIT map)": k,
                    "Estimated Energy (kWh)": round(v, 3),
                    "Est. Cost (₹)": round(v * tariff_inr, 2),
                }
                for k, v in appliance_kwh.items()
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
            plot_cols = [f"{k}_W" for k in appliance_kwh]
            fig_app = px.line(pred_df.tail(2500), x="timestamp", y=plot_cols, title="Estimated Appliance Power (Recent Window)")
            st.plotly_chart(fig_app, use_container_width=True)

    with tabs[2]:
        alerts_path = CONFIG.evaluation_dir / "results" / f"anomaly_alerts_{house}.csv"
        if alerts_path.exists():
            alerts_df = pd.read_csv(alerts_path)
            st.dataframe(alerts_df, use_container_width=True)
        else:
            st.info("No anomaly alerts CSV found yet.")

    with tabs[3]:
        exp_bundle = load_json_safe(CONFIG.evaluation_dir / "results" / f"explainability_{house}.json")
        rf_imp = exp_bundle.get("rf_feature_importances", {})
        if rf_imp:
            chosen = st.selectbox("Random Forest Model", list(rf_imp.keys()))
            imp_df = pd.DataFrame(rf_imp[chosen])
            st.plotly_chart(px.bar(imp_df, x="feature", y="importance", title=f"RF Feature Importance — {chosen}"), use_container_width=True)
        else:
            st.info("Run `python -m src.explainability.insights --house CLEAN_House2` to populate evidence.")

    with tabs[4]:
        st.subheader("Saved Evaluation Artifacts")
        for fname in [f"baseline_{house}.json", f"cnn_{house}.json", f"anomaly_{house}.json"]:
            data = load_json_safe(CONFIG.evaluation_dir / "metrics" / fname)
            if data:
                st.markdown(f"**{fname}**")
                st.json(data)

        st.subheader("Limitations & Ethics")
        for item in load_json_safe(CONFIG.evaluation_dir / "results" / f"explainability_{house}.json").get("limitations", []):
            st.write(f"- {item}")


if __name__ == "__main__":
    main()