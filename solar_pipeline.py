"""
SOLAR AI unified pipeline.
Orchestrates validation, anomaly review and performance analysis for imported CSV data.
"""

from __future__ import annotations

import pandas as pd

from solar_data_engine import process_measurements
from solar_anomaly_engine import flag_power_anomalies
from solar_performance_engine import performance_summary, estimate_energy_kwh


def run_analysis_pipeline(
    uploaded_df: pd.DataFrame,
    rated_capacity_w: float | None = None,
    prediction_column: str = "predicted_power_w",
) -> dict:
    """Run available analysis stages on a dataframe and return their results."""
    data_result = process_measurements(uploaded_df)
    if data_result.get("errors"):
        return {
            "data": data_result.get("data", uploaded_df),
            "validation": data_result,
            "anomalies": None,
            "performance": None,
            "energy": None,
            "errors": data_result["errors"],
        }

    clean_df = data_result["data"].copy()

    anomaly_result = flag_power_anomalies(
        clean_df,
        power_column="actual_power_w",
        rated_capacity_w=rated_capacity_w,
    )

    performance_result = None
    if prediction_column in clean_df.columns:
        performance_result = performance_summary(
            clean_df,
            actual_col="actual_power_w",
            predicted_col=prediction_column,
        )
    else:
        performance_result = {
            "errors": [f"No '{prediction_column}' column; prediction comparison skipped."],
            "metrics": {},
            "data": clean_df,
        }

    energy_result = estimate_energy_kwh(
        clean_df,
        power_col="actual_power_w",
        timestamp_col="timestamp",
    ) if "timestamp" in clean_df.columns else {
        "errors": ["Energy integration requires a timestamp column."],
        "energy_kwh": None,
    }

    return {
        "data": clean_df,
        "validation": data_result,
        "anomalies": anomaly_result,
        "performance": performance_result,
        "energy": energy_result,
        "errors": [],
    }
