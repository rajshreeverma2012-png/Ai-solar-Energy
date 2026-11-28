"""SOLAR AI alert-rule engine. Alerts are informational review prompts."""
from __future__ import annotations


def evaluate_alerts(
    predicted_power_w=None,
    actual_power_w=None,
    rated_capacity_w=None,
    irradiance_w_m2=None,
    temperature_c=None,
    missing_data=False,
    prediction_uncertainty_pct=None,
):
    alerts = []
    status = "normal"

    if missing_data:
        alerts.append({"level": "info", "code": "MISSING_DATA",
                       "message": "Some data is missing. Check the input source and timestamps."})

    try:
        capacity = float(rated_capacity_w) if rated_capacity_w is not None else None
        actual = float(actual_power_w) if actual_power_w is not None else None
        predicted = float(predicted_power_w) if predicted_power_w is not None else None
        irradiance = float(irradiance_w_m2) if irradiance_w_m2 is not None else None
        temp = float(temperature_c) if temperature_c is not None else None
    except (TypeError, ValueError):
        return {"status": "input_error", "alerts": [{"level": "warning", "code": "INVALID_INPUT",
                "message": "One or more numeric inputs are invalid."}]}

    if capacity and capacity > 0 and actual is not None:
        if actual > capacity * 1.05:
            alerts.append({"level": "warning", "code": "CAPACITY_EXCEEDED",
                          "message": "Measured power exceeds 105% of entered rated capacity. Review the data and system rating."})
        if actual < 0:
            alerts.append({"level": "warning", "code": "NEGATIVE_POWER",
                          "message": "Negative power reading detected. Review sensor conventions and data quality."})

    if irradiance is not None and irradiance >= 500 and actual is not None and capacity and capacity > 0:
        if actual < capacity * 0.15:
            alerts.append({"level": "review", "code": "LOW_OUTPUT_HIGH_IRRADIANCE",
                          "message": "Low measured output with high irradiance. Review readings, shading and system conditions; this is not a diagnosis."})

    if predicted is not None and actual is not None:
        difference = abs(actual - predicted)
        reference = capacity if capacity and capacity > 0 else max(abs(predicted), 1.0)
        if difference / reference > 0.20:
            alerts.append({"level": "review", "code": "PREDICTION_MISMATCH",
                          "message": "Measured and predicted power differ substantially. Review data alignment, weather and model assumptions."})

    if temp is not None and temp >= 60:
        alerts.append({"level": "review", "code": "HIGH_TEMPERATURE_READING",
                       "message": "A high temperature reading was entered. Confirm the sensor and refer to equipment specifications."})

    if prediction_uncertainty_pct is not None:
        try:
            uncertainty = float(prediction_uncertainty_pct)
            if uncertainty >= 30:
                alerts.append({"level": "info", "code": "HIGH_UNCERTAINTY",
                              "message": "Prediction uncertainty is high; treat the forecast as approximate."})
        except (TypeError, ValueError):
            pass

    if any(a["level"] == "warning" for a in alerts):
        status = "warning"
    elif any(a["level"] == "review" for a in alerts):
        status = "review"
    elif alerts:
        status = "info"

    if not alerts:
        alerts.append({"level": "info", "code": "NO_RULES_TRIGGERED",
                       "message": "No alerts triggered by the rules supplied. This does not guarantee system health."})

    return {"status": status, "alerts": alerts}
