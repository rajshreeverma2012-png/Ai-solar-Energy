"""SOLAR AI history/logging helpers for CSV-based session records."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

DEFAULT_COLUMNS = [
    "timestamp", "irradiance_w_m2", "temperature_c", "cloud_cover_pct",
    "predicted_power_w", "actual_power_w", "source"
]


def prepare_history_record(values: dict) -> pd.DataFrame:
    """Normalize a dictionary of values into a single history row."""
    row = {col: values.get(col) for col in DEFAULT_COLUMNS}
    if row["timestamp"] is None:
        row["timestamp"] = pd.Timestamp.now().isoformat(timespec="seconds")
    return pd.DataFrame([row], columns=DEFAULT_COLUMNS)


def append_history(values: dict, file_path: str | Path = "solar_history.csv") -> dict:
    """Append one record to CSV. This helper is not called automatically."""
    path = Path(file_path)
    row = prepare_history_record(values)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        row.to_csv(path, mode="a", header=not exists, index=False)
        return {"status": "ok", "path": str(path), "rows_added": 1}
    except OSError as exc:
        return {"status": "error", "message": str(exc)}


def load_history(file_path: str | Path = "solar_history.csv") -> dict:
    """Load local CSV history if present."""
    path = Path(file_path)
    if not path.exists():
        return {"status": "missing", "data": pd.DataFrame(columns=DEFAULT_COLUMNS),
                "message": "No history file found yet."}
    try:
        df = pd.read_csv(path)
        return {"status": "ok", "data": df}
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        return {"status": "error", "data": pd.DataFrame(columns=DEFAULT_COLUMNS),
                "message": str(exc)}


def summarize_history(df: pd.DataFrame) -> dict:
    """Summarize a local history dataset without assuming sensor measurements."""
    if df is None or df.empty:
        return {"records": 0, "message": "No records to summarize."}
    summary = {"records": int(len(df))}
    for col in ("predicted_power_w", "actual_power_w", "irradiance_w_m2", "temperature_c"):
        if col in df:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.empty:
                summary[col] = {"minimum": float(vals.min()), "maximum": float(vals.max()),
                                "average": float(vals.mean())}
    if "timestamp" in df:
        timestamps = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
        if not timestamps.empty:
            summary["first_timestamp"] = timestamps.min().isoformat()
            summary["last_timestamp"] = timestamps.max().isoformat()
    return summary
