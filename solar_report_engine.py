"""
SOLAR AI report helper.
Builds a plain-text summary from supplied solar analysis results.
"""

from __future__ import annotations

from datetime import datetime
import pandas as pd


def build_solar_report(
    *,
    project_name: str = "SOLAR AI",
    location: str = "Not supplied",
    panel_capacity_w: float | None = None,
    predicted_power_w: float | None = None,
    measured_power_w: float | None = None,
    estimated_energy_kwh: float | None = None,
    analytics: dict | None = None,
    anomaly_summary: dict | None = None,
    notes: str = "",
) -> str:
    analytics = analytics or {}
    anomaly_summary = anomaly_summary or {}
    lines = [
        f"{project_name} — Analysis Report",
        "=" * 42,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Location: {location}",
        "",
        "SYSTEM SUMMARY",
        "-" * 22,
    ]

    fields = [
        ("Panel/system capacity (W)", panel_capacity_w),
        ("Predicted power (W)", predicted_power_w),
        ("Measured power (W)", measured_power_w),
        ("Estimated energy (kWh)", estimated_energy_kwh),
    ]
    for label, value in fields:
        lines.append(f"{label}: {value if value is not None else 'Not available'}")

    lines += ["", "PERFORMANCE METRICS", "-" * 22]
    for key, value in analytics.items():
        lines.append(f"{key}: {value}")

    lines += ["", "DATA REVIEW", "-" * 22]
    for key, value in anomaly_summary.items():
        lines.append(f"{key}: {value}")

    if notes.strip():
        lines += ["", "NOTES", "-" * 22, notes.strip()]

    lines += [
        "",
        "LIMITATIONS",
        "-" * 22,
        "Values in this report are estimates or imported measurements, as labelled.",
        "Imported readings are not independently verified.",
        "This report is educational and is not a certified engineering assessment.",
    ]
    return "\n".join(lines)


def report_to_csv(data: pd.DataFrame) -> bytes:
    """Return supplied report/analysis table as UTF-8 CSV."""
    return data.to_csv(index=False).encode("utf-8")
