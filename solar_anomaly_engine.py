"""
SOLAR AI anomaly analysis helper.

This is a lightweight, rule-based educational module for flagging unusual
measurement patterns in imported solar readings. It is not a safety system
and does not diagnose hardware faults.
"""

from __future__ import annotations

import pandas as pd


def flag_power_anomalies(
    data: pd.DataFrame,
    power_column: str = "actual_power_w",
    irradiance_column: str | None = "irradiance_w_m2",
    temperature_column: str | None = "panel_temperature_c",
    rated_capacity_w: float | None = None,
) -> dict:
    """Return a copied dataframe with simple anomaly flags and explanations."""
    df = data.copy()
    warnings: list[str] = []
    if power_column not in df.columns:
        return {
            "data": df,
            "warnings": warnings,
            "errors": [f"Required power column '{power_column}' is missing."],
            "summary": {},
        }

    df[power_column] = pd.to_numeric(df[power_column], errors="coerce")
    df["anomaly_flag"] = False
    df["anomaly_reason"] = ""

    missing = df[power_column].isna()
    df.loc[missing, "anomaly_flag"] = True
    df.loc[missing, "anomaly_reason"] = "Missing or invalid power value"

    negative = df[power_column] < 0
    df.loc[negative, "anomaly_flag"] = True
    df.loc[negative, "anomaly_reason"] = "Negative power reading"

    if rated_capacity_w is not None and rated_capacity_w > 0:
        over_capacity = df[power_column] > rated_capacity_w * 1.05
        df.loc[over_capacity, "anomaly_flag"] = True
        df.loc[over_capacity, "anomaly_reason"] = (
            df.loc[over_capacity, "anomaly_reason"].astype(str)
            + ("; " if df.loc[over_capacity, "anomaly_reason"].ne("").any() else "")
            + "Power exceeds rated capacity by more than 5%"
        )

    # Context checks: very low power during substantial irradiance is flagged
    # only as a pattern for review, not as a confirmed fault.
    if irradiance_column and irradiance_column in df.columns:
        df[irradiance_column] = pd.to_numeric(df[irradiance_column], errors="coerce")
        context_low = (
            (df[irradiance_column] >= 500)
            & (df[power_column].notna())
            & (df[power_column] <= 0)
        )
        df.loc[context_low, "anomaly_flag"] = True
        df.loc[context_low, "anomaly_reason"] = (
            df.loc[context_low, "anomaly_reason"].astype(str)
            + ("; " if df.loc[context_low, "anomaly_reason"].ne("").any() else "")
            + "No output despite substantial irradiance (review reading)"
        )

    # Robust outlier flag based on the median absolute deviation.
    valid_power = df[power_column].dropna()
    if len(valid_power) >= 5:
        median = valid_power.median()
        mad = (valid_power - median).abs().median()
        if mad > 0:
            robust_z = (df[power_column] - median).abs() / (1.4826 * mad)
            outlier = robust_z > 4.5
            df.loc[outlier, "anomaly_flag"] = True
            df.loc[outlier, "anomaly_reason"] = (
                df.loc[outlier, "anomaly_reason"].astype(str)
                + ("; " if df.loc[outlier, "anomaly_reason"].ne("").any() else "")
                + "Unusual power value compared with this dataset"
            )
        else:
            warnings.append("Outlier detection skipped because readings have no spread.")

    summary = {
        "rows": int(len(df)),
        "flagged_rows": int(df["anomaly_flag"].sum()),
        "review_only": True,
    }
    return {"data": df, "warnings": warnings, "errors": [], "summary": summary}
