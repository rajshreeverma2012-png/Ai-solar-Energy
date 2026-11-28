# SOLAR AI — Real-life upgrade bundle

## Files
- `app.py`: Streamlit dashboard, live-weather fetch, three estimates, scenario analytics, forecast, CSV measurement import.
- `solar_model.py`: Random Forest demonstration model; training data is synthetic.
- `solar_assistant.py`: local rule-based educational assistant.
- `requirements.txt`: Python dependencies.
- `solar_measurements_template.csv`: example format for user-provided voltage/current records.

## Start the software
From this folder, in a terminal:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Importing recorded measurements
In the System Status tab, import a CSV containing these column names:
- `voltage_v`
- `current_a`

Optional columns: `timestamp`, `temperature_c`.
The app computes power in watts as voltage × current and plots the uploaded records. This is a file-import feature, not a live hardware connection.

## Important status
- Weather information is retrieved from Open-Meteo when requested.
- ML is trained on synthetic demonstration data, not verified real panel data.
- Physics calculations are simplified estimates.
- Imported measurement files are user-provided and not independently validated.
- The software does not automatically connect to sensors, solar panels, inverters, or electrical hardware.
- Do not treat the estimates as engineering, installation, safety, or financial advice.

This bundle was integrated but the app was not launched or tested as part of this update.
