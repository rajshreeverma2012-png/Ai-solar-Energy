"""
SOLAR AI performance analytics helper.
Computes descriptive metrics for supplied prediction/measurement data.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def performance_summary(
    data: pd.DataFrame,
    actual_col: str = "actual_power_w",
    predicted_col: str = "predicted_power_w",
    timestamp_col: str = "timestamp",
) -> dict:
    df = data.copy()
    errors = []
    if actual_col not in df.columns or predicted_col not in df.columns:
        return {"errors": [f"Required columns: {actual_col}, {predicted_col}"], "metrics": {}, "data": df}

    df[actual_col] = pd.to_numeric(df[actual_col], errors="coerce")
    df[predicted_col] = pd.to_numeric(df[predicted_col], errors="coerce")
    paired = df[actual_col].notna() & df[predicted_col].notna()
    paired_df = df.loc[paired].copy()

    if paired_df.empty:
        return {"errors": ["No valid paired actual and predicted power values."], "metrics": {}, "data": df}

    actual = paired_df[actual_col].astype(float)
    predicted = paired_df[predicted_col].astype(float)
    error = predicted - actual
    abs_error = error.abs()

    metrics = {
        "samples": int(len(paired_df)),
        "mean_actual_w": float(actual.mean()),
        "mean_predicted_w": float(predicted.mean()),
        "mae_w": float(abs_error.mean()),
        "rmse_w": float(np.sqrt((error ** 2).mean())),
        "mean_bias_w": float(error.mean()),
        "max_absolute_error_w": float(abs_error.max()),
    }

    nonzero = actual.abs() > 0
    if nonzero.any():
        metrics["mean_absolute_percentage_error_pct"] = float(
            (abs_error.loc[nonzero] / actual.loc[nonzero].abs()).mean() * 100
        )
    else:
        errors.append("MAPE omitted because all actual power values are zero.")

    paired_df["signed_error_w"] = error
    paired_df["absolute_error_w"] = abs_error
    paired_df["prediction_status"] = np.where(
        error > 0, "Over-prediction", np.where(error < 0, "Under-prediction", "Exact")
    )

    if timestamp_col in paired_df.columns:
        paired_df[timestamp_col] = pd.to_datetime(paired_df[timestamp_col], errors="coerce")
        paired_df = paired_df.sort_values(timestamp_col)

    return {"errors": errors, "metrics": metrics, "data": paired_df}


def estimate_energy_kwh(
    data: pd.DataFrame,
    power_col: str = "actual_power_w",
    timestamp_col: str = "timestamp",
) -> dict:
    """Estimate energy using trapezoidal integration of timestamped power samples."""
    df = data.copy()
    if power_col not in df.columns or timestamp_col not in df.columns:
        return {"errors": ["Energy integration requires power and timestamp columns."], "energy_kwh": None}

    df[power_col] = pd.to_numeric(df[power_col], errors="coerce")
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.dropna(subset=[power_col, timestamp_col]).sort_values(timestamp_col)
    if len(df) < 2:
        return {"errors": ["At least two valid timestamped readings are required."], "energy_kwh": None}

    seconds = df[timestamp_col].astype("int64") / 1e9
    hours = np.diff(seconds) / 3600
    power = df[power_col].to_numpy(dtype=float)
    # Trapezoidal integration between successive samples, in Wh.
    wh = np.sum((power[:-1] + power[1:]) / 2 * hours)
    return {"errors": [], "energy_kwh": float(wh / 1000)}
