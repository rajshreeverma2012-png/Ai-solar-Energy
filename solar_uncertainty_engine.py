"""SOLAR AI prediction uncertainty indicators (educational estimates)."""
from __future__ import annotations

import math


def prediction_range(predicted_power_w: float, uncertainty_pct: float = 15.0,
                    rated_capacity_w: float | None = None) -> dict:
    """Create a simple transparent range around a prediction.

    uncertainty_pct is a user/model-assumed percentage, not a statistically
    validated confidence interval.
    """
    try:
        predicted = float(predicted_power_w)
        uncertainty = float(uncertainty_pct)
    except (TypeError, ValueError):
        return {"status": "invalid_input", "message": "Prediction and uncertainty must be numeric."}

    if not math.isfinite(predicted) or not math.isfinite(uncertainty):
        return {"status": "invalid_input", "message": "Inputs must be finite numbers."}
    if predicted < 0 or uncertainty < 0 or uncertainty > 100:
        return {"status": "invalid_input", "message": "Prediction must be non-negative and uncertainty between 0 and 100."}

    low = predicted * (1 - uncertainty / 100)
    high = predicted * (1 + uncertainty / 100)
    if rated_capacity_w is not None:
        try:
            capacity = float(rated_capacity_w)
            if capacity > 0 and math.isfinite(capacity):
                low = max(0.0, low)
                high = min(capacity, high)
        except (TypeError, ValueError):
            pass

    return {
        "status": "ok",
        "predicted_power_w": round(predicted, 2),
        "lower_estimate_w": round(max(0.0, low), 2),
        "upper_estimate_w": round(max(0.0, high), 2),
        "assumed_uncertainty_pct": round(uncertainty, 2),
        "note": "Illustrative range based on an assumed uncertainty percentage; not a validated statistical confidence interval.",
    }


def uncertainty_from_data_quality(missing_pct: float = 0.0,
                                 prediction_error_pct: float | None = None,
                                 weather_stale: bool = False) -> dict:
    """Produce a heuristic uncertainty suggestion from data-quality indicators."""
    try:
        missing = float(missing_pct)
    except (TypeError, ValueError):
        missing = 0.0
    missing = min(100.0, max(0.0, missing))

    uncertainty = 10.0 + missing * 0.35
    reasons = []
    if missing > 0:
        reasons.append(f"{missing:.1f}% missing data")
    if prediction_error_pct is not None:
        try:
            err = max(0.0, float(prediction_error_pct))
            uncertainty += min(30.0, err * 0.5)
            reasons.append(f"historical prediction error indicator: {err:.1f}%")
        except (TypeError, ValueError):
            pass
    if weather_stale:
        uncertainty += 10.0
        reasons.append("weather data marked stale")

    uncertainty = min(60.0, uncertainty)
    return {
        "suggested_uncertainty_pct": round(uncertainty, 1),
        "reasons": reasons or ["No additional data-quality penalties supplied."],
        "note": "Heuristic suggestion only; requires validation against real measured data.",
    }
