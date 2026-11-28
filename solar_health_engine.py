"""SOLAR AI health and performance indicator engine.

Educational analytics only; this is not a certified inspection or fault diagnosis.
"""
from __future__ import annotations

import pandas as pd


def _clamp(value, low=0.0, high=100.0):
    return max(low, min(high, float(value)))


def analyse_solar_health(
    df: pd.DataFrame,
    rated_capacity_w: float | None = None,
    actual_col: str = "actual_power_w",
    predicted_col: str = "predicted_power_w",
    irradiance_col: str = "irradiance_w_m2",
    temperature_col: str = "temperature_c",
) -> dict:
    """Return a transparent, data-driven health indicator and review notes."""
    if df is None or df.empty:
        return {"status": "no_data", "health_score": None,
                "summary": "No readings supplied.", "factors": [], "alerts": []}

    data = df.copy()
    factors, alerts = [], []
    score = 100.0

    if actual_col not in data:
        return {"status": "missing_actual_power", "health_score": None,
                "summary": f"Required measured-power column '{actual_col}' is missing.",
                "factors": [], "alerts": ["Provide measured power readings to calculate this indicator."]}

    actual = pd.to_numeric(data[actual_col], errors="coerce")
    valid = actual.dropna()
    if valid.empty:
        return {"status": "invalid_data", "health_score": None,
                "summary": "No valid measured power readings found.", "factors": [],
                "alerts": ["Check imported readings and column format."]}

    if (valid < 0).any():
        alerts.append("Negative measured-power values detected; review data quality.")
        score -= 15

    if rated_capacity_w is not None and rated_capacity_w > 0:
        above = (valid > rated_capacity_w * 1.05).mean()
        if above > 0:
            alerts.append(f"{above:.1%} of valid readings exceed 105% of rated capacity; review.")
            score -= min(20, 20 * above)

    # Only compare prediction and measurement on paired rows.
    if predicted_col in data:
        pred = pd.to_numeric(data[predicted_col], errors="coerce")
        paired = pd.DataFrame({"actual": actual, "predicted": pred}).dropna()
        if len(paired) >= 2:
            mae = float((paired.actual - paired.predicted).abs().mean())
            reference = rated_capacity_w if rated_capacity_w and rated_capacity_w > 0 else max(float(paired.actual.max()), 1.0)
            error_pct = 100 * mae / max(float(reference), 1.0)
            penalty = min(35, error_pct * 0.5)
            score -= penalty
            factors.append({"name": "Prediction-to-measurement discrepancy",
                           "value": round(error_pct, 2), "unit": "% of reference capacity",
                           "penalty": round(penalty, 2)})
            if error_pct > 20:
                alerts.append("Large prediction-versus-measurement difference; review weather, inputs and data alignment.")

    # Low-output pattern at sufficiently high irradiance is only a review flag.
    if irradiance_col in data:
        irradiance = pd.to_numeric(data[irradiance_col], errors="coerce")
        mask = irradiance >= 500
        subset = pd.DataFrame({"actual": actual, "irradiance": irradiance}).loc[mask].dropna()
        if len(subset) >= 3 and rated_capacity_w and rated_capacity_w > 0:
            normalized = subset.actual / rated_capacity_w
            low_share = (normalized < 0.15).mean()
            if low_share >= 0.5:
                alerts.append("Low output appears in several high-irradiance readings; check data, shading and system conditions.")
                score -= min(20, 20 * low_share)
            factors.append({"name": "High-irradiance readings reviewed",
                           "value": int(len(subset)), "unit": "readings", "penalty": 0})

    if temperature_col in data:
        temps = pd.to_numeric(data[temperature_col], errors="coerce").dropna()
        if not temps.empty:
            factors.append({"name": "Temperature data coverage", "value": int(len(temps)),
                           "unit": "readings", "penalty": 0})

    score = round(_clamp(score), 1)
    if score >= 90:
        label = "Good data indicator"
    elif score >= 70:
        label = "Review recommended"
    else:
        label = "Needs data/system review"

    return {
        "status": "ok",
        "health_score": score,
        "label": label,
        "summary": "An indicative score based on available readings and simple review rules; not a diagnosis.",
        "factors": factors,
        "alerts": alerts or ["No review flags triggered by the rules used. This does not guarantee system health."],
        "valid_readings": int(len(valid)),
    }
