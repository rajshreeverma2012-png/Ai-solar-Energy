"""SOLAR AI model helpers.

The default model is trained on synthetic educational data. A separate helper
allows training a model from a user's labelled CSV/DataFrame when real records
are available; that helper is not automatically invoked by the dashboard.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURE_COLUMNS = ["irradiance", "temperature", "cloud_cover", "panel_area", "efficiency"]


def _make_demo_training_data(seed=42, n=6000):
    """Synthetic demonstration dataset; it is not validated panel data."""
    rng = np.random.default_rng(seed)
    irradiance = rng.uniform(0, 1200, n)
    temperature = rng.uniform(0, 50, n)
    cloud_cover = rng.uniform(0, 100, n)
    panel_area = rng.uniform(1, 30, n)
    efficiency = rng.uniform(5, 25, n)
    effective_irradiance = irradiance * (1 - cloud_cover / 100)
    temperature_factor = np.maximum(0.75, 1 - np.maximum(0, temperature - 25) * 0.004)
    power_kw = effective_irradiance * panel_area * (efficiency / 100) * temperature_factor / 1000
    X = np.column_stack([irradiance, temperature, cloud_cover, panel_area, efficiency])
    return X, power_kw


def _new_model():
    return RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)


def build_model():
    """Build the default Random Forest model from synthetic demo data."""
    X, y = _make_demo_training_data()
    model = _new_model()
    model.fit(X, y)
    return model


def train_from_measured_dataframe(dataframe):
    """Train a model from labelled CSV records (power target is in watts).

    Required columns: FEATURE_COLUMNS plus `target_power_w`. The function
    returns a model and its cleaned feature/target data. It intentionally does
    not alter the dashboard's default model automatically.
    """
    df = dataframe.copy()
    missing = set(FEATURE_COLUMNS + ["target_power_w"]) - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    df = df[FEATURE_COLUMNS + ["target_power_w"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 20:
        raise ValueError("At least 20 complete labelled rows are required for this training helper.")
    if (df["target_power_w"] < 0).any():
        raise ValueError("Target power values must not be negative.")
    X = df[FEATURE_COLUMNS].to_numpy()
    y = df["target_power_w"].to_numpy() / 1000.0  # model output convention is kW
    model = _new_model()
    model.fit(X, y)
    return model, df


def predict_power(model, irradiance, temperature, cloud_cover, panel_area, efficiency):
    """Return predicted power in kW, matching the training target convention."""
    features = [[irradiance, temperature, cloud_cover, panel_area, efficiency]]
    return float(model.predict(features)[0])
