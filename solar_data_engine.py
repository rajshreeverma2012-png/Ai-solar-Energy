"""
SOLAR AI measured-data validation and comparison engine.
This module is designed for CSV-based educational solar measurements.
It does not connect to hardware or claim that imported data is live.
"""

from __future__ import annotations

import pandas as pd
import numpy as np


def process_measurements(uploaded_csv: pd.DataFrame) -> dict:
    """
    Validate and process an uploaded dataframe.

    Accepted power input:
      - voltage_v + current_a (power is calculated), OR
      - actual_power_w (power is supplied directly)

    Optional columns:
      - timestamp
      - predicted_power_w

    Returns: {"data": processed dataframe, "warnings": list[str], "errors": list[str]}
    """
    df = uploaded_csv.copy()
    warnings = []
    errors = []

    # Normalize column names for easier matching.
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    if df.empty:
        return {"data": df, "warnings": warnings, "errors": ["CSV contains no rows."]}

    if "actual_power_w" not in df.columns:
        if {"voltage_v", "current_a"}.issubset(df.columns):
            for col in ("voltage_v", "current_a"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["actual_power_w"] = df["voltage_v"] * df["current_a"]
        else:
            errors.append(
                "CSV must contain either actual_power_w or both voltage_v and current_a."
            )
            return {"data": df, "warnings": warnings, "errors": errors}
    else:
        df["actual_power_w"] = pd.to_numeric(df["actual_power_w"], errors="coerce")

    if "predicted_power_w" in df.columns:
        df["predicted_power_w"] = pd.to_numeric(df["predicted_power_w"], errors="coerce")
    else:
        warnings.append(
            "No predicted_power_w column found. Import data first; predictions can be added later."
        )

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        invalid_time = df["timestamp"].isna().sum()
        if invalid_time:
            warnings.append(f"{invalid_time} timestamp(s) could not be parsed.")

    # Mark rows with invalid power values.
    bad_power = df["actual_power_w"].isna() | ~np.isfinite(df["actual_power_w"])
    if bad_power.any():
        warnings.append(f"{int(bad_power.sum())} row(s) have missing or invalid actual power.")

    # Negative power is not expected for this simple educational DC-output dataset.
    negative = df["actual_power_w"] < 0
    if negative.any():
        warnings.append(f"{int(negative.sum())} row(s) contain negative power values.")

    # Keep rows with usable actual power for metric calculations.
    valid = df["actual_power_w"].notna() & np.isfinite(df["actual_power_w"])
    valid_df = df.loc[valid].copy()

    if "predicted_power_w" in valid_df.columns:
        paired = valid_df["predicted_power_w"].notna() & np.isfinite(valid_df["predicted_power_w"])
        valid_df.loc[paired, "absolute_error_w"] = (
            valid_df.loc[paired, "actual_power_w"] - valid_df.loc[paired, "predicted_power_w"]
        ).abs()
        valid_df.loc[paired, "signed_error_w"] = (
            valid_df.loc[paired, "predicted_power_w"] - valid_df.loc[paired, "actual_power_w"]
        )
        nonzero_actual = paired & (valid_df["actual_power_w"] != 0)
        valid_df.loc[nonzero_actual, "percentage_error"] = (
            valid_df.loc[nonzero_actual, "absolute_error_w"]
            / valid_df.loc[nonzero_actual, "actual_power_w"].abs()
        ) * 100

    # Simple interval-energy estimate only when timestamps are present.
    if "timestamp" in valid_df.columns and len(valid_df) > 1:
        valid_df = valid_df.sort_values("timestamp")
        intervals = valid_df["timestamp"].diff().dt.total_seconds() / 3600
        valid_df["interval_hours"] = intervals
        # Energy for each sample is estimated using the interval to the next sample.
        next_intervals = valid_df["timestamp"].shift(-1).sub(valid_df["timestamp"]).dt.total_seconds() / 3600
        valid_df["interval_hours"] = next_intervals
        valid_df["estimated_energy_wh"] = valid_df["actual_power_w"] * valid_df["interval_hours"]
        warnings.append(
            "Energy uses the time interval to the next timestamp; the final row has no interval."
        )

    metrics = {}
    if "predicted_power_w" in valid_df.columns:
        paired = valid_df["predicted_power_w"].notna() & np.isfinite(valid_df["predicted_power_w"])
        pair_df = valid_df.loc[paired]
        if len(pair_df):
            err = pair_df["predicted_power_w"] - pair_df["actual_power_w"]
            metrics = {
                "paired_rows": int(len(pair_df)),
                "mae_w": float(err.abs().mean()),
                "rmse_w": float(np.sqrt((err ** 2).mean())),
                "mean_bias_w": float(err.mean()),
            }
            denom = pair_df["actual_power_w"].abs()
            nonzero = denom > 0
            if nonzero.any():
                metrics["mean_absolute_percentage_error_pct"] = float(
                    (err.loc[nonzero].abs() / denom.loc[nonzero]).mean() * 100
                )

    return {
        "data": valid_df,
        "warnings": warnings,
        "errors": errors,
        "metrics": metrics,
    }


def make_comparison_csv(processed_df: pd.DataFrame) -> bytes:
    """Return processed comparison data as UTF-8 CSV bytes."""
    return processed_df.to_csv(index=False).encode("utf-8")
