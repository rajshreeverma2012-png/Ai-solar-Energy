import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests

from solar_model import build_model, predict_power
from solar_assistant import solar_answer

st.set_page_config(
    page_title="SOLAR AI | Smart Energy",
    page_icon="☀️",
    layout="wide",
)

# ---------------------- STYLE ----------------------
st.markdown("""
<style>
.stApp { background: #07111f; color: #eaf2ff; }
[data-testid="stSidebar"] { background: #0b1728; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
.hero {
  padding: 1.25rem 1.5rem; border-radius: 18px;
  background: linear-gradient(110deg, #0e2741, #12334a 60%, #153c3c);
  border: 1px solid #24435b; margin-bottom: 1rem;
}
.hero h1 { color: #f5fbff; margin: 0; font-size: 2.3rem; }
.hero p { color: #a9c8dd; margin: .35rem 0 0 0; }
.metric-card {
  background: #0d1b2d; border: 1px solid #1d3852;
  border-radius: 16px; padding: 1rem; min-height: 118px;
}
.metric-label { color: #91adc5; font-size: .88rem; }
.metric-value { color: #f5fbff; font-size: 1.85rem; font-weight: 700; margin-top: .25rem; }
.metric-note { color: #8db4c9; font-size: .78rem; }
.section-title { color: #d9efff; font-weight: 700; font-size: 1.2rem; }
div[data-testid="stMetric"] {
  background: #0d1b2d; border: 1px solid #1d3852;
  border-radius: 14px; padding: 12px 15px;
}
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #0d1b2d; border-radius: 10px; padding: 8px 14px; }
</style>
""", unsafe_allow_html=True)

# ---------------------- MODEL ----------------------
@st.cache_resource
def get_model():
    return build_model()

model = get_model()

def get_prediction(irradiance, temperature, cloud_cover, area, efficiency):
    """Call the project's model with the current simulation values."""
    try:
        result = predict_power(
            model,
            irradiance,
            temperature,
            cloud_cover,
            area,
            efficiency,
        )
        if isinstance(result, (list, tuple, np.ndarray)):
            result = float(np.asarray(result).reshape(-1)[0])
        # solar_model predicts kW; convert to watts for a consistent dashboard.
        return max(0.0, float(result) * 1000.0)
    except TypeError:
        # Compatibility fallback for model functions with different signatures.
        try:
            result = predict_power(model, irradiance, temperature, cloud_cover, area, efficiency)
            return max(0.0, float(result) * 1000.0)
        except Exception as exc:
            st.error(f"Prediction function issue: {exc}")
            return 0.0
    except Exception as exc:
        st.error(f"Prediction function issue: {exc}")
        return 0.0


def physics_solar_power(irradiance, ambient_temperature, area, efficiency,
                        noct_c=45.0, temperature_coefficient=-0.004, system_losses=0.14):
    """Simplified physics estimate using irradiance, area, efficiency and temperature.
    Returns estimated DC watts; it is not a substitute for panel measurements.
    """
    irradiance = max(0.0, float(irradiance))
    area = max(0.0, float(area))
    efficiency_fraction = max(0.0, float(efficiency)) / 100.0
    # Approximate cell temperature from ambient temperature and irradiance (NOCT method).
    cell_temperature = float(ambient_temperature) + ((noct_c - 20.0) / 800.0) * irradiance
    temperature_factor = 1.0 + temperature_coefficient * (cell_temperature - 25.0)
    temperature_factor = max(0.0, temperature_factor)
    gross_power = irradiance * area * efficiency_fraction * temperature_factor
    estimated_dc_power = gross_power * (1.0 - system_losses)
    return max(0.0, estimated_dc_power), cell_temperature



def rated_panel_power(irradiance, ambient_temperature, panel_watts, panel_count,
                     system_losses_pct, temp_coefficient_pct, noct_c):
    """Simplified nameplate-based PV estimate; coefficient is percent per °C."""
    capacity = max(0.0, float(panel_watts) * int(panel_count))
    irradiance = max(0.0, float(irradiance))
    cell_temp = float(ambient_temperature) + ((float(noct_c) - 20.0) / 800.0) * irradiance
    correction = max(0.0, 1.0 + (float(temp_coefficient_pct) / 100.0) * (cell_temp - 25.0))
    raw = capacity * (irradiance / 1000.0) * correction * (1.0 - max(0.0, min(1.0, float(system_losses_pct)/100.0)))
    return min(capacity, max(0.0, raw)), cell_temp, capacity

# ---------------------- REAL WEATHER ----------------------
@st.cache_data(ttl=600, show_spinner=False)
def fetch_weather_for_city(city_name):
    """Fetch geocoding and current weather from Open-Meteo (no API key)."""
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo_response = requests.get(
        geo_url, params={"name": city_name, "count": 1, "language": "en", "format": "json"},
        timeout=12,
    )
    geo_response.raise_for_status()
    geo_json = geo_response.json()
    matches = geo_json.get("results") or []
    if not matches:
        raise ValueError("City not found. Check spelling or try a nearby larger city.")
    place = matches[0]
    forecast_url = "https://api.open-meteo.com/v1/forecast"
    weather_response = requests.get(
        forecast_url,
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,cloud_cover,shortwave_radiation,is_day",
            "timezone": "auto",
        },
        timeout=12,
    )
    weather_response.raise_for_status()
    weather_json = weather_response.json()
    current = weather_json.get("current", {})
    return {
        "place": f'{place.get("name", city_name)}, {place.get("admin1", "")}, {place.get("country", "")}'.strip(", "),
        "temperature": current.get("temperature_2m"),
        "cloud_cover": current.get("cloud_cover"),
        "irradiance": current.get("shortwave_radiation"),
        "is_day": current.get("is_day"),
        "time": current.get("time"),
        "timezone": weather_json.get("timezone"),
    }

# ---------------------- HOURLY FORECAST ----------------------
@st.cache_data(ttl=600, show_spinner=False)
def fetch_hourly_forecast(city_name):
    geo_response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city_name, "count": 1, "language": "en", "format": "json"},
        timeout=12,
    )
    geo_response.raise_for_status()
    matches = geo_response.json().get("results") or []
    if not matches:
        raise ValueError("City not found. Try a nearby larger city.")
    place = matches[0]
    forecast_response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "hourly": "temperature_2m,cloud_cover,shortwave_radiation",
            "forecast_days": 1,
            "timezone": "auto",
        },
        timeout=12,
    )
    forecast_response.raise_for_status()
    payload = forecast_response.json()
    hourly = payload.get("hourly", {})
    frame = pd.DataFrame({
        "Time": hourly.get("time", []),
        "Temperature (°C)": hourly.get("temperature_2m", []),
        "Cloud Cover (%)": hourly.get("cloud_cover", []),
        "Solar Radiation (W/m²)": hourly.get("shortwave_radiation", []),
    })
    place_name = f'{place.get("name", city_name)}, {place.get("admin1", "")}, {place.get("country", "")}'.strip(", ")
    return place_name, frame

# ---------------------- HEADER ----------------------
st.markdown("""
<div class="hero">
  <h1>☀️ SOLAR AI</h1>
  <p>Smart Solar Energy Prediction & Analysis • Science Exhibition Demo</p>
</div>
""", unsafe_allow_html=True)

# ---------------------- SIDEBAR ----------------------
st.sidebar.markdown("## 🌦️ Real Weather + Solar Simulation")
st.sidebar.caption("Fetch current weather, or keep using the manual demo sliders.")

if "weather_data" not in st.session_state:
    st.session_state.weather_data = None
if "weather_error" not in st.session_state:
    st.session_state.weather_error = ""
if "hourly_forecast" not in st.session_state:
    st.session_state.hourly_forecast = None
if "forecast_place" not in st.session_state:
    st.session_state.forecast_place = ""
if "forecast_error" not in st.session_state:
    st.session_state.forecast_error = ""

city_name = st.sidebar.text_input("City for live weather", value="Patna", key="weather_city")
if st.sidebar.button("🌤️ Fetch current weather", use_container_width=True):
    try:
        fetched = fetch_weather_for_city(city_name.strip())
        st.session_state.weather_data = fetched
        st.session_state.weather_error = ""
        if fetched.get("irradiance") is not None:
            st.session_state["irradiance_slider"] = int(round(float(fetched["irradiance"]) / 25) * 25)
        if fetched.get("temperature") is not None:
            st.session_state["temperature_slider"] = int(round(float(fetched["temperature"])))
        if fetched.get("cloud_cover") is not None:
            st.session_state["cloud_slider"] = int(round(float(fetched["cloud_cover"]) / 5) * 5)
    except Exception as exc:
        st.session_state.weather_error = f"Weather fetch failed: {exc}"

if st.session_state.weather_error:
    st.sidebar.error(st.session_state.weather_error)
if st.sidebar.button("📅 Load today's hourly forecast", use_container_width=True):
    try:
        forecast_place, forecast_frame = fetch_hourly_forecast(city_name.strip())
        st.session_state.forecast_place = forecast_place
        st.session_state.hourly_forecast = forecast_frame
        st.session_state.forecast_error = ""
    except Exception as exc:
        st.session_state.forecast_error = f"Forecast fetch failed: {exc}"
if st.session_state.forecast_error:
    st.sidebar.error(st.session_state.forecast_error)
if st.session_state.weather_data:
    wd = st.session_state.weather_data
    st.sidebar.success(f"Weather loaded: {wd['place']}")
    st.sidebar.caption(f"Updated: {wd.get('time', 'time unavailable')} ({wd.get('timezone', 'local time')})")
    st.sidebar.caption("Weather source: Open-Meteo")
else:
    st.sidebar.info("No live weather loaded yet. The controls below are simulated.")

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Panel & Weather Inputs")
irradiance = st.sidebar.slider("Solar irradiance (W/m²)", 0, 1200, 800, 25, key="irradiance_slider")
temperature = st.sidebar.slider("Ambient temperature (°C)", -5, 55, 30, 1, key="temperature_slider")
cloud_cover = st.sidebar.slider("Cloud cover (%)", 0, 100, 20, 5, key="cloud_slider")
area = st.sidebar.slider("Panel area (m²)", 1.0, 50.0, 5.0, 0.5, key="area_slider")
efficiency = st.sidebar.slider("Panel efficiency (%)", 5.0, 30.0, 18.0, 0.5, key="efficiency_slider")

st.sidebar.markdown("### 🔋 Real Panel Specifications")
panel_watts = st.sidebar.number_input("Rated watts per panel (W)", min_value=1, max_value=2000, value=400, step=25)
panel_count = st.sidebar.number_input("Panel quantity", min_value=1, max_value=1000, value=2, step=1)
system_losses_pct = st.sidebar.slider("Estimated system losses (%)", 0.0, 40.0, 14.0, 1.0)
temp_coefficient_pct = st.sidebar.slider("Power temperature coefficient (%/°C)", -1.0, 0.0, -0.4, 0.05)
noct_c = st.sidebar.slider("NOCT (°C)", 25.0, 60.0, 45.0, 1.0)

st.sidebar.divider()
st.sidebar.markdown("### 🎛️ Demo Presets")
preset = st.sidebar.selectbox("Choose a scenario", ["Custom", "Sunny Day", "Partly Cloudy", "Cloudy Day"])
if preset != "Custom":
    st.sidebar.info("Preset selected. Preset conditions temporarily override live-weather values.")
    if preset == "Sunny Day":
        irradiance, temperature, cloud_cover = 1000, 32, 5
    elif preset == "Partly Cloudy":
        irradiance, temperature, cloud_cover = 650, 28, 45
    else:
        irradiance, temperature, cloud_cover = 300, 24, 85

# ---------------------- PREDICTION ----------------------
predicted_power = get_prediction(irradiance, temperature, cloud_cover, area, efficiency)
physics_power, estimated_cell_temperature = physics_solar_power(
    irradiance, temperature, area, efficiency
)
rated_power, rated_cell_temp, total_capacity = rated_panel_power(
    irradiance, temperature, panel_watts, panel_count, system_losses_pct,
    temp_coefficient_pct, noct_c
)
daylight_hours = 5.0  # illustrative equivalent production hours
estimated_energy = predicted_power * daylight_hours / 1000.0
estimated_energy_wh = predicted_power * daylight_hours

if st.session_state.weather_data and preset == "Custom":
    weather_display = st.session_state.weather_data
    st.markdown(
        f"**Live weather loaded:** {weather_display['place']} · "
        f"{weather_display.get('temperature')}°C · {weather_display.get('cloud_cover')}% cloud cover · "
        f"{weather_display.get('irradiance')} W/m² shortwave radiation"
    )
    st.caption("These real weather inputs are passed into the prototype ML model; the model itself is still trained on synthetic data.")

st.markdown("### 📊 Live Prediction & Calculation")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("ML Predicted Power", f"{predicted_power:,.1f} W")
with c2:
    st.metric("Physics-based Estimate", f"{physics_power:,.1f} W")
with c3:
    st.metric("Illustrative Daily Energy (ML)", f"{estimated_energy:,.2f} kWh")
with c4:
    st.metric("Conditions", f"{cloud_cover}% clouds", f"{irradiance} W/m² irradiance")

st.caption("ML output is synthetic-trained. Physics outputs are estimates. Cloud cover is displayed as context; irradiance is the primary input in the physics equations. No real panel measurements are collected automatically.")
c5, c6, c7 = st.columns(3)
c5.metric("Rated-panel Physics", f"{rated_power:,.1f} W")
c6.metric("Total Panel Capacity", f"{total_capacity:,.0f} W")
c7.metric("Estimated Cell Temperature", f"{rated_cell_temp:.1f} °C")


# ---------------------- TABS ----------------------
tab_dashboard, tab_analytics, tab_assistant, tab_exhibition, tab_report, tab_recommendations, tab_showcase, tab_status, tab_forecast, tab_data_lab, tab_energy_planner, tab_monitoring, tab_analysis, tab_insights, tab_lab, tab_decision, tab_experiment_report, tab_scientific_comparison, tab_live_sensor, tab_sensor_prediction, tab_quality, tab_reliability, tab_daily_energy, tab_audit, tab_environment, tab_diagnostics, tab_maintenance, tab_data_intelligence, tab_smart_dashboard, tab_alerts, tab_optimizer = st.tabs(
    ["🏠 Dashboard", "📈 Analytics", "🤖 Solar AI Assistant", "🎓 About Project", "📄 Report Generator", "💡 Recommendations", "🌱 Showcase", "🖥️ System Status", "📅 Forecast", "🧪 Measured Data Lab", "⚡ Energy Planner", "📡 Smart Monitor", "🧠 Prediction Analysis", "✨ Intelligent Insights", "🔬 Simulation Laboratory", "🧭 Decision Engine", "🧾 Experiment Report Builder", "🔍 Scientific Comparison", "📡 Live Sensor Center", "⚡ Sensor-to-Power Estimator", "🧪 Data Quality Checker", "📊 Estimate Range", "🔋 Daily Energy & Appliance Match", "🧰 Project Audit", "🌍 Environmental Impact", "🔧 Solar Diagnostics", "🛠️ Maintenance Center", "🧠 Data Intelligence Center", "🚀 Smart Prediction Dashboard", "🚨 Smart Alerts", "⚙️ Optimization Advisor"]
)


with tab_decision:
    st.markdown("### 🧭 Solar AI Decision Engine")
    st.caption("A rule-based decision aid that interprets the current simulation inputs. It is not an autonomous or validated engineering system.")
    dcol1, dcol2 = st.columns(2)
    with dcol1:
        st.metric("Current predicted output", f"{predicted_power:,.1f} W")
        st.metric("Irradiance", f"{irradiance:,.0f} W/m²")
        st.metric("Temperature", f"{temperature:.1f} °C")
    with dcol2:
        st.metric("Cloud cover", f"{cloud_cover:.0f}%")
        st.metric("Estimated daily energy", f"{estimated_energy:.2f} kWh")
        st.metric("Physics estimate", f"{physics_power:,.1f} W")
    st.markdown("#### Decision-style observations")
    observations = []
    if irradiance >= 800:
        observations.append("High irradiance: conditions are relatively favorable for PV output.")
    elif irradiance >= 450:
        observations.append("Moderate irradiance: output may be below a strong-sun reference.")
    else:
        observations.append("Low irradiance: expect reduced output compared with bright conditions.")
    if temperature >= 35:
        observations.append("High ambient temperature: panel heating may reduce conversion efficiency.")
    elif temperature <= 15:
        observations.append("Cool ambient conditions: temperature-related losses may be lower, depending on irradiance.")
    if cloud_cover >= 70:
        observations.append("Heavy cloud cover is reported; irradiance is the key input used for the power estimate.")
    elif cloud_cover <= 20:
        observations.append("Low cloud cover is reported; clear conditions are indicated.")
    if predicted_power > physics_power * 1.25:
        observations.append("The ML and physics estimates differ notably. Treat both as estimates and investigate model assumptions.")
    elif physics_power > predicted_power * 1.25:
        observations.append("The physics and ML estimates differ notably. Treat both as estimates and investigate model assumptions.")
    else:
        observations.append("The ML and physics estimates are in a similar range for these inputs.")
    for item in observations:
        st.info(item)
    st.markdown("#### Suggested next steps")
    st.write("• Compare this scenario with the Sunny Day and Cloudy Day presets.")
    st.write("• Record measured readings if a safely supervised, suitable measurement setup is available.")
    st.write("• Use the scenario comparison and CSV export tools to document your experiment.")
    st.warning("This engine uses simple rules and estimates, not a trained decision model. Results are illustrative and do not verify actual system performance.")

with tab_dashboard:
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### ☀️ Illustrative Daily Output Curve")
        hours = np.arange(6, 19)
        shape = np.maximum(0, np.sin((hours - 6) / 12 * np.pi))
        # Illustrative curve scaled to the model's current estimate.
        curve = predicted_power * shape
        chart_df = pd.DataFrame({"Hour": hours, "Illustrative Power (W)": curve})
        fig = px.area(chart_df, x="Hour", y="Illustrative Power (W)")
        fig.update_layout(
            paper_bgcolor="#07111f", plot_bgcolor="#07111f",
            font_color="#d9efff", margin=dict(l=10, r=10, t=25, b=10),
            xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### 🧾 Current Inputs")
        st.write(f"**Irradiance:** {irradiance} W/m²")
        st.write(f"**Temperature:** {temperature} °C")
        st.write(f"**Cloud cover:** {cloud_cover}%")
        st.write(f"**Panel area:** {area} m²")
        st.write(f"**Efficiency:** {efficiency}%")
        st.write(f"**Panel array:** {panel_count} × {panel_watts} W = {total_capacity:,.0f} W")
        st.write(f"**System losses:** {system_losses_pct:.0f}% · **NOCT:** {noct_c:.0f} °C · **Temp coefficient:** {temp_coefficient_pct:.2f}%/°C")
        st.info("Change the sidebar values to explore estimated output. Actual panel output requires measurements.")
        st.markdown("#### Model Comparison")
        comparison_df = pd.DataFrame({
            "Method": ["Synthetic-trained ML", "Area-based physics", "Rated-panel physics"],
            "Estimated Power (W)": [predicted_power, physics_power, rated_power],
        })
        comparison_fig = px.bar(comparison_df, x="Method", y="Estimated Power (W)", text_auto=".1f")
        comparison_fig.update_layout(
            paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff",
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
        )
        st.plotly_chart(comparison_fig, use_container_width=True)

with tab_analytics:
    st.markdown("#### Scenario Comparison")
    scenarios = [
        ("Sunny", 1000, 30, 5),
        ("Partly cloudy", 650, 28, 45),
        ("Cloudy", 300, 24, 85),
    ]
    scenario_rows = []
    for label, irr, temp, clouds in scenarios:
        power = get_prediction(irr, temp, clouds, area, efficiency)
        scenario_rows.append({
            "Scenario": label,
            "Irradiance (W/m²)": irr,
            "Temperature (°C)": temp,
            "Cloud cover (%)": clouds,
            "ML Power (W)": power,
            "Area-based Physics (W)": physics_solar_power(irr, temp, area, efficiency)[0],
            "Rated-panel Physics (W)": rated_panel_power(irr, temp, panel_watts, panel_count, system_losses_pct, temp_coefficient_pct, noct_c)[0],
            "Illustrative Energy (kWh/day)": rated_panel_power(irr, temp, panel_watts, panel_count, system_losses_pct, temp_coefficient_pct, noct_c)[0] * daylight_hours / 1000,
        })
    scenario_df = pd.DataFrame(scenario_rows)
    scenario_chart_df = scenario_df.melt(
        id_vars=["Scenario"],
        value_vars=["ML Power (W)", "Area-based Physics (W)", "Rated-panel Physics (W)"],
        var_name="Method", value_name="Estimated Power (W)"
    )
    fig2 = px.bar(scenario_chart_df, x="Scenario", y="Estimated Power (W)", color="Method", barmode="group")
    fig2.update_layout(
        paper_bgcolor="#07111f", plot_bgcolor="#07111f",
        font_color="#d9efff", margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
    )
    st.plotly_chart(fig2, use_container_width=True)
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download scenario report (CSV)",
        data=scenario_df.to_csv(index=False).encode("utf-8"),
        file_name="solar_ai_scenario_report.csv",
        mime="text/csv",
    )

    st.markdown("#### Temperature Sensitivity (illustrative)")
    temps = list(range(10, 51, 5))
    temp_rows = []
    for temp in temps:
        p = get_prediction(irradiance, temp, cloud_cover, area, efficiency)
        temp_rows.append({"Temperature (°C)": temp, "Predicted Power (W)": p})
    temp_df = pd.DataFrame(temp_rows)
    fig3 = px.line(temp_df, x="Temperature (°C)", y="Predicted Power (W)", markers=True)
    fig3.update_layout(
        paper_bgcolor="#07111f", plot_bgcolor="#07111f",
        font_color="#d9efff", margin=dict(l=10, r=10, t=25, b=10),
        xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
    )
    st.plotly_chart(fig3, use_container_width=True)

with tab_assistant:
    st.markdown("#### 🤖 SOLAR AI — Advanced Assistant")
    st.caption("Educational solar-science helper using current simulation values and built-in explanations.")

    current_context = {
        "Irradiance": f"{irradiance:.0f} W/m²",
        "Ambient temperature": f"{temperature:.1f} °C",
        "Cloud cover": f"{cloud_cover:.0f}%",
        "Panel area": f"{area:.1f} m²",
        "Efficiency": f"{efficiency:.1f}%",
        "ML estimate": f"{predicted_power:.1f} W",
        "Physics estimate": f"{physics_power:.1f} W",
        "Rated-panel estimate": f"{rated_power:.1f} W",
        "Daily energy (illustrative)": f"{estimated_energy:.2f} kWh",
        "Panel configuration": f"{panel_count} × {panel_watts} W"
    }
    with st.expander("📌 Current simulation context", expanded=False):
        st.json(current_context)

    solar_knowledge = {
        "photovoltaic": "Photovoltaic (PV) cells convert light into electrical energy. In a semiconductor, light energizes charge carriers and the cell structure helps create electrical current.",
        "irradiance": "Solar irradiance is incoming solar power per unit area, commonly measured in W/m². In this simulation, it is a key input to the estimates.",
        "cloud": "Clouds can reduce direct sunlight and change diffuse light. Cloud-cover percentage is only a simplified weather indicator; irradiance is a more direct input to the power equations here.",
        "temperature": "PV cell temperature affects output. Many silicon modules produce less power as cell temperature rises above their reference temperature. Ambient and cell temperatures are not identical.",
        "efficiency": "Efficiency is the fraction of incoming solar energy converted to electrical power under specified conditions. The simplified area-based estimate uses irradiance, area and efficiency.",
        "random forest": "Random Forest combines predictions from multiple decision trees. It can model nonlinear relationships, but its performance depends on the quality and representativeness of training data.",
        "machine learning": "Machine learning finds patterns in example data. SOLAR AI's model is trained on synthetic demonstration data and has not been validated with measured panel data.",
        "power": "Electrical power is measured in watts. For a simple DC measurement, power is approximately voltage multiplied by current: P = V × I.",
        "energy": "Energy is power over time. At constant power, Wh = W × hours; 1,000 Wh = 1 kWh. Solar power varies during the day, so this app's daily energy value is illustrative.",
        "battery": "Battery planning depends on energy demand, usable capacity, backup duration, losses and battery specifications. This app's battery figures are educational approximations, not a design recommendation.",
        "loss": "System losses can include wiring, conversion, dust, mismatch and other factors. This project applies simplified loss assumptions rather than measuring losses.",
        "limitations": "The ML model uses synthetic data, physics calculations are simplified, and no real panel or sensor is connected. Outputs are illustrative and not validated engineering forecasts.",
        "project": "SOLAR AI is a student science-exhibition prototype combining Python, Streamlit, charts, simplified solar physics, weather data and a synthetic-data-trained ML model."
    }

    # Offline topic guard + basic multilingual response layer. This is not a full translator or LLM.
    def detect_solar_language(q):
        ql = q.lower()
        if any(x in ql for x in ["ह", "क्या", "क्यों", "कैसे", "सौर", "ऊर्जा", "बिजली", "बादल", "तापमान"]):
            return "Hindi"
        if any(x in ql for x in ["bonjour", "pourquoi", "comment", "énergie solaire", "soleil"]):
            return "French"
        if any(x in ql for x in ["hola", "cómo", "energia solar", "energía solar", "por qué"]):
            return "Spanish"
        if any(x in ql for x in ["你好", "太阳能", "光伏", "为什么", "怎么样"]):
            return "Chinese"
        if any(x in ql for x in ["こんにちは", "太陽光", "なぜ", "どう"]):
            return "Japanese"
        if any(x in ql for x in ["안녕", "태양광", "왜", "어떻게"]):
            return "Korean"
        return "English"

    def advanced_solar_answer(question):
        q = question.lower().strip()
        lang = detect_solar_language(question)
        # Conversational follow-up handling: reuse the previous project question
        # when the current prompt is a short follow-up (e.g., "why?", "explain it").
        followup_phrases = ["why?", "how?", "explain it", "explain that", "tell me more", "more details", "what about that", "and then?", " इसका क्या", "क्यों?", "कैसे?", "और बताओ"]
        is_followup = len(q.split()) <= 7 or any(phrase in q for phrase in followup_phrases)
        previous_question = ""
        if st.session_state.get("solar_ai_chat_history"):
            previous_question = st.session_state.solar_ai_chat_history[-1][0].lower()
        if is_followup and previous_question:
            q_for_context = q + " " + previous_question
        else:
            q_for_context = q
        # Domain gate: keep assistant responses focused on this exhibition project.
        solar_terms = ["solar", "sun", "panel", "photovoltaic", "pv", "irradiance", "cloud", "temperature", "energy", "power", "watt", "kwh", "battery", "efficiency", "physics", "machine learning", "random forest", "prediction", "predict", "simulation", "experiment", "exhibition", "science", "voltage", "current", "formula", "calculate", "analyse", "analyze", "project", "सौर", "ऊर्जा", "पैनल", "बिजली", "धूप", "सूरज", "तापमान", "बादल", "वोल्ट", "करंट", "विज्ञान", "प्रयोग", "मॉडल", "गणना", "预测", "太阳能", "光伏", "太陽光"]
        is_related = any(term in q_for_context for term in solar_terms)
        if not is_related:
            redirects = {
                "Hindi": "मैं SOLAR AI प्रोजेक्ट से जुड़े सवालों में मदद कर सकता हूँ—सौर ऊर्जा, पैनल, मौसम, गणना, ML मॉडल, ग्राफ और विज्ञान प्रदर्शनी। कृपया प्रोजेक्ट से संबंधित सवाल पूछें।",
                "French": "Je peux répondre aux questions liées au projet SOLAR AI : énergie solaire, panneaux, météo, calculs, modèle ML et expériences. Posez une question liée au projet.",
                "Spanish": "Puedo ayudar con preguntas relacionadas con SOLAR AI: energía solar, paneles, clima, cálculos, ML y experimentos. Haz una pregunta sobre el proyecto.",
                "Chinese": "我可以回答 SOLAR AI 项目相关问题，例如太阳能、光伏板、天气、计算、机器学习和实验。请提出项目相关问题。",
                "Japanese": "SOLAR AIプロジェクトに関する太陽光、パネル、天候、計算、機械学習、実験について回答できます。プロジェクト関連の質問をしてください。",
                "Korean": "SOLAR AI 프로젝트의 태양광, 패널, 날씨, 계산, 머신러닝 및 실험 관련 질문을 도와드릴 수 있습니다. 프로젝트 관련 질문을 해주세요."
            }
            return redirects.get(lang, "I am the SOLAR AI project assistant. I can help with solar energy, photovoltaic panels, weather inputs, calculations, predictions, machine learning, graphs, experiments and this exhibition project. Please ask a project-related question.")

        answers = []
        if is_followup and previous_question:
            answers.append(f"**Follow-up context:** You're continuing your earlier SOLAR AI question: *{previous_question}*. I'll interpret your short follow-up in that context where possible.")
        if any(word in q_for_context for word in ["current", "right now", "this simulation", "my output", "my result", "analyse", "analyze", "अभी", "वर्तमान", "परिणाम"]):
            answers.append(f"**Current simulation:** irradiance {irradiance:.0f} W/m², ambient temperature {temperature:.1f} °C, cloud cover {cloud_cover:.0f}%, area {area:.1f} m² and efficiency {efficiency:.1f}%. Estimates: ML {predicted_power:.1f} W, area-based physics {physics_power:.1f} W and rated-panel physics {rated_power:.1f} W. Illustrative ML energy estimate: {estimated_energy:.2f} kWh/day.")
        if any(word in q_for_context for word in ["compare", "difference", "disagree", "versus", "vs", "तुलना", "अंतर"]):
            gap = abs(predicted_power - physics_power)
            answers.append(f"**Estimate comparison:** ML is {predicted_power:.1f} W and area-based physics is {physics_power:.1f} W, a difference of {gap:.1f} W. Different assumptions mean this difference does not establish which estimate is more accurate.")
        if any(word in q_for_context for word in ["experiment", "test", "science fair", "exhibition", "प्रयोग", "प्रदर्शनी"]):
            answers.append("**Experiment idea:** change one input at a time and keep the remaining settings constant. Compare irradiance at 300, 600 and 900 W/m² while keeping temperature, area and efficiency fixed. Record results in a table and graph.")
        if any(word in q_for_context for word in ["calculate", "formula", "equation", "volt", "current", "सूत्र", "गणना"]):
            answers.append("**Useful formulas:** DC power ≈ voltage × current (P = V × I). Energy at constant power is E = P × time. Divide Wh by 1,000 to convert to kWh.")
        if any(word in q_for_context for word in ["cloud", "बादल", "nuage", "nube"]):
            answers.append(solar_knowledge["cloud"])
        if any(word in q_for_context for word in ["temperature", "heat", "तापमान", "गर्मी"]):
            answers.append(solar_knowledge["temperature"])
        if any(word in q_for_context for word in ["photovoltaic", "pv cell", "solar cell", "सौर सेल", "फोटोवोल्टिक"]):
            answers.append(solar_knowledge["photovoltaic"])
        if any(word in q_for_context for word in ["machine learning", "random forest", "ml", "मशीन लर्निंग"]):
            answers.append(solar_knowledge["machine learning"] + " " + solar_knowledge["random forest"])
        if any(word in q_for_context for word in ["limit", "limitation", "accurate", "accuracy", "सीमा", "सटीक"]):
            answers.append(solar_knowledge["limitations"])
        if not answers:
            try:
                fallback = solar_answer(question, irradiance, temperature, cloud_cover, area, efficiency, predicted_power / 1000.0, estimated_energy)
                if fallback and isinstance(fallback, str):
                    answers.append(fallback)
            except Exception:
                pass
        if not answers:
            answers.append("I can help with this SOLAR AI project topic. Ask about solar cells, irradiance, weather, power and energy, calculations, the ML model, predictions, charts, experiments or the project's limitations.")
        if lang == "Hindi":
            answers.append("\n\n**भाषा नोट:** मैंने आपके सवाल को हिंदी-संबंधित पहचाना है। इस ऑफलाइन संस्करण में कुछ हिंदी प्रश्न पहचाने जाते हैं, लेकिन सभी भाषाओं में पूर्ण अनुवाद अभी उपलब्ध नहीं है।")
        elif lang != "English":
            answers.append(f"\n\n**Language note:** I detected {lang}. This offline prototype recognizes a few phrases, but it cannot yet translate or reason fluently in every language.")
        return "\n\n".join(answers)

    quick_questions = [
        "Analyze my current simulation",
        "Why do ML and physics estimates differ?",
        "How do clouds affect solar output?",
        "Suggest a science exhibition experiment",
        "Explain photovoltaic cells",
        "What are the limitations of this model?"
    ]
    if "solar_ai_chat_history" not in st.session_state:
        st.session_state.solar_ai_chat_history = []
    with st.expander("⚡ Quick questions", expanded=True):
        quick_cols = st.columns(2)
        for idx, q in enumerate(quick_questions):
            if quick_cols[idx % 2].button(q, key=f"solar_ai_v2_quick_{idx}"):
                st.session_state.solar_ai_pending_question = q

    pending_question = st.session_state.pop("solar_ai_pending_question", "")
    question = st.text_input("Ask Solar AI", placeholder="Ask about solar science or your current results...", key="solar_ai_v2_input")

    st.markdown("##### 🎙️ Ask using microphone")
    st.caption("Record a short question. Transcription uses an online speech-recognition service; audio may be sent for processing.")
    mic_recording = st.audio_input("Record your solar question", key="solar_ai_mic_recording")
    if mic_recording is not None:
        st.audio(mic_recording)
        if st.button("📝 Transcribe recording", key="solar_ai_transcribe"):
            try:
                import speech_recognition as sr
                recognizer = sr.Recognizer()
                with sr.AudioFile(mic_recording) as source:
                    audio_data = recognizer.record(source)
                transcribed = recognizer.recognize_google(audio_data)
                st.session_state.solar_ai_pending_question = transcribed
                st.success(f"Recognized: {transcribed}")
                st.rerun()
            except ImportError:
                st.error("Speech recognition package is missing. Install it with: pip install SpeechRecognition")
            except Exception as mic_error:
                st.error(f"Could not transcribe audio: {mic_error}. Try recording again or type your question.")

    if st.button("💬 Ask Assistant", type="primary", key="solar_ai_v2_ask"):
        if question.strip():
            st.session_state.solar_ai_pending_question = question.strip()
            st.rerun()

    if pending_question:
        answer = advanced_solar_answer(pending_question)
        st.session_state.solar_ai_chat_history.append((pending_question, answer))

    for q, a in st.session_state.solar_ai_chat_history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            st.markdown(a)

    # Optional speech playback for the most recent answer (online TTS).
    if st.session_state.solar_ai_chat_history:
        st.markdown("##### 🔊 Listen to SOLAR AI's latest answer")
        st.caption("Text-to-speech requires an internet connection and sends the answer text to the speech service.")
        if st.button("🔈 Generate spoken answer", key="solar_ai_tts_button"):
            try:
                from gtts import gTTS
                from io import BytesIO
                latest_answer = st.session_state.solar_ai_chat_history[-1][1]
                # Strip lightweight markdown for a cleaner spoken version.
                spoken_text = latest_answer.replace("**", "").replace("*", "")
                tts_lang = {"Hindi": "hi", "French": "fr", "Spanish": "es", "Chinese": "zh-CN", "Japanese": "ja", "Korean": "ko"}.get(detect_solar_language(st.session_state.solar_ai_chat_history[-1][0]), "en")
                audio_buffer = BytesIO()
                gTTS(text=spoken_text[:4500], lang=tts_lang).write_to_fp(audio_buffer)
                audio_buffer.seek(0)
                st.audio(audio_buffer, format="audio/mp3")
            except ImportError:
                st.error("Text-to-speech package missing. Install it with: pip install gTTS")
            except Exception as tts_error:
                st.error(f"Could not generate speech: {tts_error}. Please try again.")

    st.markdown("##### 📥 Download SOLAR AI app source")
    st.download_button(
        label="⬇️ Download SOLAR AI Python app",
        data=open(__file__, "rb").read(),
        file_name="app.py",
        mime="text/x-python",
        key="solar_ai_download_source",
        help="Downloads the running Streamlit app's Python source file."
    )

    if st.button("🗑️ Clear conversation", key="solar_ai_v2_clear"):
        st.session_state.solar_ai_chat_history = []
        st.rerun()
    st.caption("Educational assistant; outputs are based on built-in knowledge and simulation context. No real equipment diagnosis.")

with tab_exhibition:
    st.markdown("#### 🎓 Project Overview")
    st.write("""
**SOLAR AI** is a student science-exhibition demonstration that uses a machine-learning
model to estimate solar power output from simulated environmental and panel inputs.

**Inputs:** solar irradiance, temperature, cloud cover, panel area, and panel efficiency.

**Outputs:** estimated power, illustrative daily energy, scenario comparison, and charts.\n\n**Live weather:** optional current temperature, cloud cover and shortwave radiation from Open-Meteo.

**Technology:** Python, Streamlit, Pandas, NumPy, Plotly, and Scikit-learn.
""")
    st.warning("The ML model is trained on synthetic demo data. Predictions are for learning and demonstration, not engineering or real-world energy decisions.")
    st.markdown("#### 🧪 Exhibition Demo Suggestions")
    st.write("1. Set Sunny Day conditions and show the prediction.")
    st.write("2. Increase cloud cover and compare.")
    st.write("3. Reduce irradiance and compare.")
    st.write("4. Change panel area and efficiency to explore their effects.")
    st.write("5. Open Analytics to compare scenarios and download the CSV report.")


with tab_report:
    st.markdown("#### 📄 Generate an Exhibition Report")
    st.write("Create a simple report using the current simulation settings and prediction.")
    report_text = f"""SOLAR AI — SIMULATION REPORT
================================

Current Simulation Inputs
- Solar irradiance: {irradiance} W/m²
- Ambient temperature: {temperature} °C
- Cloud cover: {cloud_cover}%
- Panel area: {area} m²
- Panel efficiency: {efficiency}%
- Panel rating: {panel_watts} W × {panel_count} panels = {total_capacity:.0f} W
- System loss assumption: {system_losses_pct:.1f}%
- Temperature coefficient: {temp_coefficient_pct:.2f}%/°C
- NOCT: {noct_c:.1f} °C

Model Output
- ML predicted power (synthetic-trained): {predicted_power:.2f} W
- Area-based physics estimate: {physics_power:.2f} W\n- Rated-panel physics estimate: {rated_power:.2f} W\n- Estimated cell temperature (rated-panel): {rated_cell_temp:.1f} °C
- Estimated cell temperature (NOCT approximation): {estimated_cell_temperature:.1f} °C
- Illustrative daily energy (ML estimate): {estimated_energy:.3f} kWh
- Rated-panel illustrative energy (5 equivalent hours): {rated_power * daylight_hours / 1000.0:.3f} kWh
- Equivalent production-hours assumption: {daylight_hours:.1f} hours

Project Summary
SOLAR AI is an educational science-exhibition demonstration that estimates solar output
from simulated inputs using a machine-learning model.

Important Limitation
The ML model uses synthetic demonstration data and has not been validated against real
solar panel measurements. The rated-panel calculation is simplified and depends on the selected NOCT, temperature coefficient
and loss assumptions. Imported measurements are user-provided data and are not independently verified.
Outputs are illustrative, not engineering estimates.

Technology
Python, Streamlit, Pandas, NumPy, Plotly, Scikit-learn.
"""
    st.text_area("Report preview", report_text, height=330)
    st.download_button(
        "⬇️ Download current simulation report (.txt)",
        data=report_text,
        file_name="solar_ai_simulation_report.txt",
        mime="text/plain",
    )
    st.success("Report is ready to download. It includes the current slider values and model output.")



with tab_recommendations:
    st.markdown("#### 💡 Smart Recommendations")
    recommendations = []
    if irradiance < 450:
        recommendations.append("**Low irradiance:** The simulated sunlight level is low. Solar output is expected to be lower; compare with the Sunny preset.")
    elif irradiance >= 850:
        recommendations.append("**Strong sunlight:** The simulation has high irradiance. This is a favorable sunlight condition for potential solar generation.")
    else:
        recommendations.append("**Moderate sunlight:** Try the Sunny and Cloudy presets to compare how irradiance changes the prediction.")

    if cloud_cover >= 70:
        recommendations.append("**Heavy cloud cover:** Clouds can reduce sunlight reaching panels. Try reducing cloud cover to observe the change in predicted output.")
    elif cloud_cover <= 20:
        recommendations.append("**Low cloud cover:** The simulated sky is mostly clear. Cloud cover is having a smaller effect in this scenario.")
    else:
        recommendations.append("**Partial cloud cover:** Compare this setting with 0% and 90% cloud cover to explore the model's response.")

    if temperature >= 40:
        recommendations.append("**High ambient temperature:** Many PV panels can become less efficient as cell temperature rises. Ambient temperature is not the same as cell temperature.")
    elif temperature <= 15:
        recommendations.append("**Cool conditions:** Cooler temperatures can be favorable for panel efficiency, when sunlight is available.")
    else:
        recommendations.append("**Moderate temperature:** Explore temperature sensitivity in the Analytics tab.")

    if area < 5:
        recommendations.append("**Panel area:** You are simulating a small panel area. Increase area in the slider to explore how the model estimates output for a larger array.")
    elif area >= 20:
        recommendations.append("**Large simulated area:** This setting represents a larger panel area. Keep all comparisons at the same area for a fair scenario comparison.")

    if efficiency < 12:
        recommendations.append("**Efficiency setting:** Try a higher efficiency value to compare potential output, while keeping the other inputs unchanged.")
    elif efficiency >= 22:
        recommendations.append("**High efficiency setting:** This simulation uses a high efficiency value. Compare with a lower setting to understand its influence.")

    recommendations.append(f"**Panel configuration:** {panel_count} panel(s) × {panel_watts} W = {total_capacity:.0f} W rated capacity. Estimated rated-panel output under current conditions is {rated_power:.1f} W.")
    if rated_power >= total_capacity * 0.95:
        recommendations.append("**Capacity limit:** Estimate is near the nameplate ceiling; verify the input irradiance and assumptions.")
    for idx, item in enumerate(recommendations, 1):
        st.markdown(f"**{idx}.** {item}")

    st.markdown("#### Current scenario summary")
    st.info(
        f"At {irradiance} W/m² irradiance, {cloud_cover}% cloud cover, "
        f"{temperature}°C ambient temperature, {area} m² area and {efficiency}% efficiency, "
        f"the model predicts approximately **{predicted_power:.1f} W**. "
        "This is an educational simulation based on synthetic training data."
    )



with tab_showcase:
    st.markdown("#### 🌱 How SOLAR AI Works")
    st.markdown("""
**Step 1 — Inputs:** The user sets sunlight intensity, ambient temperature, cloud cover,
panel area and efficiency.

**Step 2 — Three estimates:** The app calculates a synthetic-trained ML estimate and an area-based physics estimate and a rated-panel estimate using rated capacity, estimated cell temperature,
temperature coefficient and system-loss assumptions.

**Step 3 — Comparison:** The three estimates are compared side-by-side. The physics calculation
uses assumptions and is not validated against an actual panel.

**Step 4 — Forecast:** If hourly weather is loaded, the app calculates estimated hourly
solar power and sums hourly estimates into forecast-day energy.

**Measurement path:** CSV readings with voltage and current can be imported in System Status to visualize
user-supplied measured power. No hardware is directly connected by this app yet.
""")
    st.markdown("#### ☀️ How a Solar Panel Produces Electricity")
    st.write("Solar cells convert sunlight into electrical energy using the photovoltaic effect. The software models a simplified estimate; it does not measure a real panel.")
    st.markdown("#### 🧠 Learning Check")
    quiz = st.radio(
        "Which input generally increases potential solar output when other inputs are held constant?",
        ["Increasing cloud cover", "Increasing panel area", "Reducing sunlight"],
        index=None,
        key="showcase_quiz",
    )
    if st.button("Check answer", key="showcase_check"):
        if quiz == "Increasing panel area":
            st.success("Correct! In this simplified model, a larger panel area can increase potential output.")
        elif quiz is not None:
            st.info("Try again: think about which change gives the panel more surface area to receive sunlight.")
        else:
            st.warning("Choose an answer first.")

    st.markdown("#### 🛠️ Technology Stack")
    tech_cols = st.columns(3)
    techs = [("Python", "Core programming"), ("Streamlit", "Interactive web app"), ("Scikit-learn", "Machine learning"), ("Pandas / NumPy", "Data processing"), ("Plotly", "Charts"), ("Synthetic dataset", "Demo model training")]
    for i, (name, purpose) in enumerate(techs):
        with tech_cols[i % 3]:
            st.markdown(f"**{name}**")
            st.caption(purpose)

    st.markdown("#### 🚀 Future Scope")
    st.write("- Train using measured solar panel and weather data.")
    st.write("- Connect to live weather data (with a trusted API).")
    st.write("- Add real sensor readings from a physical solar panel.")
    st.write("- Compare predictions with actual energy generation.")

    st.markdown("#### ⚠️ Current Limitations")
    st.write("This exhibition prototype uses synthetic demo data, has no live sensors, and has not been validated against real-world measurements. Its outputs are illustrative.")



with tab_status:
    st.markdown("#### 🖥️ Project System Overview")
    st.caption("This panel describes the project design and its data sources. It does not perform a system diagnostic.")
    st.markdown("##### Software Architecture")
    st.write("**User inputs → Prediction function → Estimated output → Charts, recommendations and report**")
    status_rows = [
        {"Module": "Interactive Dashboard", "Purpose": "Simulation inputs and output display", "Type": "Software feature"},
        {"Module": "ML Prediction", "Purpose": "Random Forest model prediction", "Type": "Synthetic-trained prototype"},
        {"Module": "Area-based Physics", "Purpose": "Irradiance × area × efficiency with temperature and losses", "Type": "Simplified estimate"},
        {"Module": "Rated-panel Physics", "Purpose": "Rated capacity, irradiance, NOCT temperature correction and losses", "Type": "Simplified estimate"},
        {"Module": "Measurement CSV Import", "Purpose": "Calculate measured power from supplied voltage/current records", "Type": "User-provided data; no hardware connection"},
        {"Module": "Weather / Forecast", "Purpose": "Open-Meteo real weather API", "Type": "Real weather; output remains estimated"},
        {"Module": "Analytics", "Purpose": "Scenario and temperature comparisons", "Type": "Illustrative charts"},
        {"Module": "Solar AI Assistant", "Purpose": "Local rule-based answers", "Type": "Offline helper"},
        {"Module": "Recommendations", "Purpose": "Input-based learning tips", "Type": "Rule-based"},
        {"Module": "Report Generator", "Purpose": "Download simulation summary", "Type": "Export"},
        {"Module": "Showcase", "Purpose": "Learning explanation and quiz", "Type": "Education"},
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown("##### 📥 Import measured panel readings (CSV)\nUpload a data file from a logger or measurement record to compare measured power with this estimate. This app does not connect to hardware automatically.")
    uploaded_readings = st.file_uploader("Measured solar readings CSV", type=["csv"], key="measured_readings_csv")
    if uploaded_readings is not None:
        try:
            measured_df = pd.read_csv(uploaded_readings)
            required_cols = {"voltage_v", "current_a"}
            if not required_cols.issubset(set(measured_df.columns.str.lower())):
                st.error("CSV must contain columns named voltage_v and current_a. Optional columns: timestamp, temperature_c.")
            else:
                measured_df.columns = [c.strip().lower() for c in measured_df.columns]
                measured_df["measured_power_w"] = pd.to_numeric(measured_df["voltage_v"], errors="coerce") * pd.to_numeric(measured_df["current_a"], errors="coerce")
                measured_df = measured_df.dropna(subset=["measured_power_w"])
                st.dataframe(measured_df, use_container_width=True, hide_index=True)
                if not measured_df.empty:
                    st.metric("Mean measured power", f"{measured_df['measured_power_w'].mean():,.2f} W")
                    st.metric("Peak measured power", f"{measured_df['measured_power_w'].max():,.2f} W")
                    measured_chart = px.line(measured_df, y="measured_power_w", title="Imported measured power (W)")
                    measured_chart.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff")
                    st.plotly_chart(measured_chart, use_container_width=True)
                    st.download_button("Download processed measurements", measured_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_measurements_processed.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not read the uploaded measurement file: {exc}")

    st.markdown("##### Data & Model Status")
    status_cols = st.columns(3)
    status_cols[0].metric("Training Data", "Synthetic")
    status_cols[1].metric("Live Weather", "Connected" if st.session_state.weather_data else "Not loaded")
    status_cols[2].metric("Physical Sensors", "Not connected")
    st.info("Weather can be fetched from Open-Meteo. The ML model is synthetic-trained; the physics method is simplified and assumption-based. Neither has been validated against real solar panel measurements. Outputs are illustrative.")
    st.markdown("##### Future Upgrade Roadmap")
    st.write("1. Collect measurements from a real solar panel.")
    st.write("2. Train and validate the model on measured data.")
    st.write("3. Improve weather integration and collect location-based historical weather.")
    st.write("4. Add sensor input and compare prediction with actual output.")


with tab_forecast:
    st.markdown("#### 📅 Hourly Weather & Solar Forecast")
    forecast_data = st.session_state.hourly_forecast
    if forecast_data is None or forecast_data.empty:
        st.info("Enter a city in the sidebar and click 'Load today's hourly forecast' to view forecast charts.")
    else:
        st.caption(f"Forecast location: {st.session_state.forecast_place} · Source: Open-Meteo")
        forecast_view = forecast_data.copy()
        forecast_view["Time"] = pd.to_datetime(forecast_view["Time"])
        forecast_view["Area-based Physics (W)"] = forecast_view.apply(
            lambda row: physics_solar_power(row["Solar Radiation (W/m²)"], row["Temperature (°C)"], area, efficiency)[0], axis=1
        )
        forecast_view["Rated-panel Physics (W)"] = forecast_view.apply(
            lambda row: rated_panel_power(row["Solar Radiation (W/m²)"], row["Temperature (°C)"], panel_watts, panel_count, system_losses_pct, temp_coefficient_pct, noct_c)[0], axis=1
        )
        forecast_view["Estimated Energy per Hour (kWh)"] = forecast_view["Rated-panel Physics (W)"] / 1000.0
        forecast_day_energy = forecast_view["Estimated Energy per Hour (kWh)"].sum()
        st.metric("Forecast-day energy estimate", f"{forecast_day_energy:.2f} kWh",
                 help="Sum of hourly simplified physics estimates for the selected panel settings. Forecast weather can change.")
        st.caption("Hourly rated-panel estimate uses forecast irradiance, temperature and the selected panel specifications; hourly energy assumes each forecast value represents a one-hour interval.")
        st.markdown("##### Estimated Solar Power from Hourly Forecast")
        forecast_power_chart = px.area(forecast_view, x="Time", y="Rated-panel Physics (W)")
        forecast_power_chart.update_layout(
            paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff",
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
        )
        st.plotly_chart(forecast_power_chart, use_container_width=True)
        for column, title, kind in [
            ("Solar Radiation (W/m²)", "Solar Radiation", "area"),
            ("Temperature (°C)", "Temperature", "line"),
            ("Cloud Cover (%)", "Cloud Cover", "line"),
        ]:
            st.markdown(f"##### {title}")
            if kind == "area":
                chart = px.area(forecast_view, x="Time", y=column)
            else:
                chart = px.line(forecast_view, x="Time", y=column, markers=True)
            chart.update_layout(
                paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff",
                margin=dict(l=10, r=10, t=25, b=10),
                xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"),
            )
            st.plotly_chart(chart, use_container_width=True)
        st.dataframe(forecast_view, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download hourly forecast (CSV)",
            data=forecast_view.to_csv(index=False).encode("utf-8"),
            file_name="solar_ai_hourly_forecast.csv",
            mime="text/csv",
        )
        st.caption("Forecasts can change. Solar radiation forecast is not measured panel output.")


# ---------------------- INTEGRATED MEASURED DATA LAB ----------------------
with tab_data_lab:
    st.markdown("#### 🧪 Measured Data Analysis Centre")
    st.caption("Analyse CSV readings locally in this session. Imported readings are user-provided and are not independently verified.")
    data_upload = st.file_uploader("Upload solar readings CSV", type=["csv"], key="integrated_data_lab_csv")
    if data_upload is not None:
        try:
            raw_df = pd.read_csv(data_upload)
            raw_df.columns = [str(c).strip().lower() for c in raw_df.columns]
            lab_df = raw_df.copy()
            if "actual_power_w" not in lab_df.columns:
                if {"voltage_v", "current_a"}.issubset(lab_df.columns):
                    lab_df["actual_power_w"] = pd.to_numeric(lab_df["voltage_v"], errors="coerce") * pd.to_numeric(lab_df["current_a"], errors="coerce")
                elif "measured_power_w" in lab_df.columns:
                    lab_df["actual_power_w"] = pd.to_numeric(lab_df["measured_power_w"], errors="coerce")
            else:
                lab_df["actual_power_w"] = pd.to_numeric(lab_df["actual_power_w"], errors="coerce")
            if "predicted_power_w" in lab_df.columns:
                lab_df["predicted_power_w"] = pd.to_numeric(lab_df["predicted_power_w"], errors="coerce")
            if "timestamp" in lab_df.columns:
                lab_df["timestamp"] = pd.to_datetime(lab_df["timestamp"], errors="coerce")
            if "actual_power_w" not in lab_df:
                st.error("CSV needs actual_power_w, measured_power_w, or voltage_v and current_a columns.")
            else:
                valid_actual = lab_df["actual_power_w"].dropna()
                st.markdown("##### Data validation")
                st.write(f"Rows imported: **{len(lab_df)}** · Valid power readings: **{len(valid_actual)}** · Missing/invalid power: **{lab_df['actual_power_w'].isna().sum()}**")
                if valid_actual.empty:
                    st.warning("No valid power readings to analyse.")
                else:
                    st.dataframe(lab_df, use_container_width=True, hide_index=True)
                    a, b, c = st.columns(3)
                    a.metric("Mean measured power", f"{valid_actual.mean():,.2f} W")
                    b.metric("Peak measured power", f"{valid_actual.max():,.2f} W")
                    c.metric("Reading count", f"{len(valid_actual)}")
                    st.markdown("##### Measured-power graph")
                    chart_data = lab_df.copy()
                    x_col = "timestamp" if "timestamp" in chart_data and chart_data["timestamp"].notna().any() else None
                    lab_chart = px.line(chart_data, x=x_col, y="actual_power_w", markers=True) if x_col else px.line(chart_data, y="actual_power_w", markers=True)
                    lab_chart.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff")
                    st.plotly_chart(lab_chart, use_container_width=True)

                    # Indicative rule-based review score; not an equipment diagnosis.
                    score = 100.0
                    flags = []
                    if (valid_actual < 0).any():
                        score -= 15
                        flags.append("Negative power values detected; review sensor conventions/data.")
                    if (valid_actual > total_capacity * 1.05).any():
                        score -= 15
                        flags.append("Some readings exceed 105% of configured capacity; verify data and rating.")
                    if "irradiance_w_m2" in lab_df.columns:
                        irr_values = pd.to_numeric(lab_df["irradiance_w_m2"], errors="coerce")
                        mask = (irr_values >= 500) & (lab_df["actual_power_w"] < total_capacity * 0.15)
                        if mask.fillna(False).sum() >= 3:
                            score -= 15
                            flags.append("Several low-output readings occur at high irradiance; review system conditions and data.")
                    score = max(0, min(100, score))
                    st.markdown("##### Indicative data/system review indicator")
                    st.metric("Review indicator", f"{score:.0f}/100")
                    st.caption("This simple rule-based indicator is not a certified health score or diagnosis.")
                    if flags:
                        for flag in flags:
                            st.warning(flag)
                    else:
                        st.info("No review flags triggered by these simple rules. This does not guarantee system health.")

                    # Paired predicted-vs-measured analysis
                    if "predicted_power_w" in lab_df.columns:
                        paired = lab_df[["actual_power_w", "predicted_power_w"]].dropna()
                        if len(paired) >= 2:
                            errors = paired["predicted_power_w"] - paired["actual_power_w"]
                            mae = float(errors.abs().mean())
                            rmse = float(np.sqrt(np.mean(errors ** 2)))
                            bias = float(errors.mean())
                            mape = float((errors.abs() / paired["actual_power_w"].replace(0, np.nan)).mean() * 100)
                            st.markdown("##### Prediction vs measured")
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("MAE", f"{mae:.2f} W")
                            m2.metric("RMSE", f"{rmse:.2f} W")
                            m3.metric("Mean bias", f"{bias:.2f} W")
                            m4.metric("MAPE", "N/A" if not np.isfinite(mape) else f"{mape:.2f}%")
                            compare = paired.copy()
                            compare["Reading"] = np.arange(1, len(compare)+1)
                            compare_long = compare.melt(id_vars=["Reading"], var_name="Series", value_name="Power (W)")
                            cp = px.line(compare_long, x="Reading", y="Power (W)", color="Series", markers=True)
                            cp.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff")
                            st.plotly_chart(cp, use_container_width=True)
                        else:
                            st.info("At least two paired predicted and measured readings are needed for performance metrics.")

                    # Optional timestamp-based energy estimate using trapezoidal integration.
                    if "timestamp" in lab_df.columns and lab_df["timestamp"].notna().sum() >= 2:
                        timed = lab_df[["timestamp", "actual_power_w"]].dropna().sort_values("timestamp")
                        timed = timed.drop_duplicates(subset="timestamp")
                        if len(timed) >= 2:
                            elapsed_hours = timed["timestamp"].diff().dt.total_seconds().to_numpy()[1:] / 3600.0
                            power_vals = timed["actual_power_w"].to_numpy()
                            energy_wh = float(np.sum((power_vals[:-1] + power_vals[1:]) / 2 * elapsed_hours))
                            st.metric("Estimated energy across timestamp intervals", f"{energy_wh/1000:.4f} kWh")
                            st.caption("Calculated by trapezoidal integration of timestamped readings; check timestamp spacing and recording quality.")

                    st.markdown("##### Export")
                    st.download_button("Download cleaned readings CSV", lab_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_cleaned_readings.csv", mime="text/csv")
                    report = [
                        "SOLAR AI — MEASURED DATA ANALYSIS",
                        f"Rows: {len(lab_df)}",
                        f"Valid measured-power readings: {len(valid_actual)}",
                        f"Mean measured power (W): {valid_actual.mean():.3f}",
                        f"Peak measured power (W): {valid_actual.max():.3f}",
                        f"Indicative review indicator: {score:.0f}/100",
                        "Review indicator is educational and not a certified diagnosis."
                    ]
                    st.download_button("Download analysis summary TXT", "\n".join(report), file_name="solar_ai_measurement_summary.txt", mime="text/plain")
        except Exception as exc:
            st.error(f"Could not process the CSV: {exc}")
    else:
        st.info("Upload a CSV containing measured power, or voltage_v and current_a. Optional timestamp and predicted_power_w columns enable additional analysis.")



# ---------------------- ENERGY PLANNER ----------------------
with tab_energy_planner:
    st.markdown("### ⚡ Solar Energy & Load Planner")
    st.caption("Educational estimate based on user-entered loads and assumptions; not a professional installation design.")
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.markdown("#### Daily electrical use")
        load_count = st.number_input("Number of appliances", min_value=1, max_value=20, value=3, step=1, key="planner_count")
        loads = []
        for idx in range(int(load_count)):
            with st.expander(f"Appliance {idx+1}", expanded=(idx < 3)):
                lname = st.text_input("Name", value=["LED light","Fan","Laptop"][idx] if idx < 3 else f"Appliance {idx+1}", key=f"planner_name_{idx}")
                watts = st.number_input("Rated power (W)", min_value=0.0, max_value=5000.0, value=[10.0,60.0,65.0][idx] if idx < 3 else 50.0, step=5.0, key=f"planner_w_{idx}")
                hours_use = st.number_input("Hours used per day", min_value=0.0, max_value=24.0, value=[5.0,6.0,4.0][idx] if idx < 3 else 1.0, step=0.5, key=f"planner_h_{idx}")
                loads.append({"Appliance": lname, "Power (W)": watts, "Hours/day": hours_use, "Energy (Wh/day)": watts*hours_use})
    with pcol2:
        st.markdown("#### Solar sizing assumptions")
        peak_sun = st.number_input("Peak sun hours/day", min_value=1.0, max_value=10.0, value=5.0, step=0.5, key="planner_sun")
        system_eff = st.slider("Overall system efficiency (%)", 30, 95, 75, key="planner_eff")
        reserve_days = st.slider("Battery autonomy (days)", 0.0, 3.0, 1.0, 0.5, key="planner_days")
        battery_voltage = st.selectbox("Battery voltage (for estimate)", [12, 24, 48], index=0, key="planner_bv")
        battery_dod = st.slider("Usable battery fraction (%)", 20, 100, 80, key="planner_dod")
    if loads:
        load_df = pd.DataFrame(loads)
        daily_wh = float(load_df["Energy (Wh/day)"].sum())
        pv_w = daily_wh / max(peak_sun * (system_eff/100), 0.01)
        battery_wh = daily_wh * reserve_days / max(battery_dod/100, 0.01)
        battery_ah = battery_wh / battery_voltage
        st.markdown("#### 📊 Estimate results")
        r1,r2,r3,r4 = st.columns(4)
        r1.metric("Daily consumption", f"{daily_wh/1000:.2f} kWh")
        r2.metric("Suggested PV capacity (approx.)", f"{pv_w/1000:.2f} kW")
        r3.metric("Battery energy estimate", f"{battery_wh/1000:.2f} kWh")
        r4.metric("Battery capacity estimate", f"{battery_ah:.1f} Ah @ {battery_voltage} V")
        st.dataframe(load_df, use_container_width=True, hide_index=True)
        fig_load=px.bar(load_df, x="Appliance", y="Energy (Wh/day)", title="Estimated daily energy by appliance")
        fig_load.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff")
        st.plotly_chart(fig_load, use_container_width=True)
        st.warning("These are simplified planning estimates only. Actual system sizing depends on location, wiring, equipment, safety protections, battery chemistry, and qualified review. Do not build or wire a system based solely on this calculator.")
st.markdown("---")
st.caption("SOLAR AI • Student Science Exhibition Project • synthetic ML + simplified physics estimates")


# ---------------------- SMART PERFORMANCE MONITOR ----------------------
with tab_monitoring:
    st.markdown("### 📡 Smart Performance Monitor")
    st.caption("Trend analysis and simple review flags from imported readings; not a fault diagnosis.")
    monitor_upload = st.file_uploader("Upload monitoring CSV", type=["csv"], key="monitor_csv")
    if monitor_upload is not None:
        try:
            monitor_df = pd.read_csv(monitor_upload)
            monitor_df.columns = [str(c).strip().lower() for c in monitor_df.columns]
            if "actual_power_w" not in monitor_df.columns:
                if "measured_power_w" in monitor_df.columns:
                    monitor_df["actual_power_w"] = pd.to_numeric(monitor_df["measured_power_w"], errors="coerce")
                elif {"voltage_v", "current_a"}.issubset(monitor_df.columns):
                    monitor_df["actual_power_w"] = pd.to_numeric(monitor_df["voltage_v"], errors="coerce") * pd.to_numeric(monitor_df["current_a"], errors="coerce")
            if "actual_power_w" not in monitor_df.columns:
                st.error("CSV needs actual_power_w, measured_power_w, or voltage_v and current_a.")
            else:
                monitor_df["actual_power_w"] = pd.to_numeric(monitor_df["actual_power_w"], errors="coerce")
                monitor_df = monitor_df.dropna(subset=["actual_power_w"]).copy()
                if "timestamp" in monitor_df.columns:
                    monitor_df["timestamp"] = pd.to_datetime(monitor_df["timestamp"], errors="coerce")
                    monitor_df = monitor_df.sort_values("timestamp", na_position="last")
                    monitor_df = monitor_df.reset_index(drop=True)
                if monitor_df.empty:
                    st.warning("No valid readings found.")
                else:
                    vals = monitor_df["actual_power_w"]
                    avg = float(vals.mean())
                    peak = float(vals.max())
                    low = float(vals.min())
                    variability = float(vals.std()) if len(vals) > 1 else 0.0
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Average", f"{avg:,.1f} W")
                    m2.metric("Peak", f"{peak:,.1f} W")
                    m3.metric("Minimum", f"{low:,.1f} W")
                    m4.metric("Variation (SD)", f"{variability:,.1f} W")
                    plot_x = "timestamp" if "timestamp" in monitor_df.columns and monitor_df["timestamp"].notna().any() else None
                    trend = px.line(monitor_df, x=plot_x, y="actual_power_w", markers=True) if plot_x else px.line(monitor_df, y="actual_power_w", markers=True)
                    trend.update_layout(title="Power trend (imported readings)", paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff")
                    st.plotly_chart(trend, use_container_width=True)
                    review_flags = []
                    if (vals < 0).any():
                        review_flags.append("Negative values are present; check data conventions.")
                    if len(vals) >= 5 and avg > 0 and (vals < avg * 0.25).sum() >= 3:
                        review_flags.append("Several readings are substantially below this dataset's average; review the context.")
                    if "irradiance_w_m2" in monitor_df.columns:
                        irr = pd.to_numeric(monitor_df["irradiance_w_m2"], errors="coerce")
                        if ((irr >= 500) & (vals < avg * 0.25)).sum() >= 3:
                            review_flags.append("Several low readings coincide with higher irradiance; review data and operating conditions.")
                    st.markdown("#### Review flags")
                    if review_flags:
                        for flag in review_flags:
                            st.warning(flag)
                    else:
                        st.success("No review flags from these basic rules.")
                    st.caption("Flags are only prompts for review; they do not establish a fault or system health.")
                    st.dataframe(monitor_df, use_container_width=True, hide_index=True)
                    st.download_button("Download monitoring data CSV", monitor_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_monitoring_data.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not process monitoring CSV: {exc}")
    else:
        st.info("Upload CSV data to view trends and simple review flags. Optional columns: timestamp and irradiance_w_m2.")


# ---------------------- SMART SOLAR PREDICTION ANALYSIS ----------------------
with tab_analysis:
    st.markdown("### 🧠 Smart Solar Prediction Analysis")
    st.caption("Explore how environmental conditions can change a simplified solar-panel output estimate.")
    a1, a2, a3 = st.columns(3)
    with a1:
        analysis_panel_w = st.number_input("Panel rating (W)", min_value=50, max_value=5000, value=500, step=50, key="analysis_panel_w")
    with a2:
        analysis_irr = st.slider("Sunlight / irradiance (W/m²)", 0, 1200, 800, key="analysis_irr")
    with a3:
        analysis_temp = st.slider("Panel temperature (°C)", -10, 90, 35, key="analysis_temp")
    a4, a5 = st.columns(2)
    with a4:
        analysis_loss = st.slider("System losses (%)", 0, 50, 15, key="analysis_loss")
    with a5:
        analysis_temp_coeff = st.slider("Temperature coefficient (%/°C above 25°C)", -1.0, 0.0, -0.4, 0.05, key="analysis_coeff")

    irradiance_factor = max(0.0, analysis_irr / 1000.0)
    temperature_factor = max(0.0, 1.0 + (analysis_temp - 25.0) * (analysis_temp_coeff / 100.0))
    loss_factor = 1.0 - analysis_loss / 100.0
    analysis_estimate = analysis_panel_w * irradiance_factor * temperature_factor * loss_factor
    st.metric("Estimated output under these conditions", f"{analysis_estimate:,.1f} W")
    st.caption("Illustrative calculation: panel rating × irradiance fraction × temperature adjustment × loss factor. This is not a measured value or validated forecast.")

    scenarios = []
    for label, irr, temp in [("Sunny", 950, 30), ("Partly cloudy", 600, 35), ("Cloudy", 300, 32), ("Rainy / very cloudy", 150, 28)]:
        tf = max(0.0, 1.0 + (temp - 25.0) * (analysis_temp_coeff / 100.0))
        pw = analysis_panel_w * (irr / 1000.0) * tf * loss_factor
        scenarios.append({"Scenario": label, "Irradiance (W/m²)": irr, "Temperature (°C)": temp, "Estimated output (W)": pw})
    scenario_df = pd.DataFrame(scenarios)
    st.markdown("#### 🌤️ Condition comparison")
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    scenario_fig = px.bar(scenario_df, x="Scenario", y="Estimated output (W)", color="Scenario", title="Illustrative output across weather scenarios")
    scenario_fig.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff", showlegend=False)
    st.plotly_chart(scenario_fig, use_container_width=True)

    if analysis_irr < 300:
        st.info("Low irradiance is the main limiting factor in this selected example; increasing sunlight input raises the estimate.")
    elif analysis_temp > 45:
        st.info("The selected panel temperature is high. The temperature adjustment reduces the illustrative output estimate.")
    else:
        st.success("With these selected inputs, the estimate reflects irradiance, temperature adjustment and the chosen system-loss allowance.")
    st.warning("This analysis is educational. The model uses simplified assumptions and should not be used to design, wire, or certify a real solar system.")


# ---------------------- SOLAR AI INTELLIGENT INSIGHTS ----------------------
with tab_insights:
    st.markdown("### ✨ Solar AI Intelligent Insights Engine")
    st.caption("Rule-based synthesis of selected conditions and illustrative estimates; not a validated forecast or fault diagnosis.")
    c1, c2, c3 = st.columns(3)
    with c1:
        insight_irr = st.slider("Irradiance (W/m²)", 0, 1200, 700, key="insight_irr")
    with c2:
        insight_temp = st.slider("Panel temperature (°C)", -10, 90, 35, key="insight_temp")
    with c3:
        insight_rating = st.number_input("Panel/system rating (W)", 50, 10000, 1000, 50, key="insight_rating")
    c4, c5 = st.columns(2)
    with c4:
        insight_loss = st.slider("Assumed system losses (%)", 0, 50, 15, key="insight_loss")
    with c5:
        insight_coeff = st.slider("Temperature coefficient (%/°C above 25°C)", -1.0, 0.0, -0.4, 0.05, key="insight_coeff")
    temp_factor = max(0.0, 1.0 + (insight_temp - 25.0) * insight_coeff / 100.0)
    insight_output = insight_rating * (insight_irr / 1000.0) * temp_factor * (1.0 - insight_loss / 100.0)
    reference = insight_rating * (1.0 - insight_loss / 100.0)
    relative = insight_output / reference * 100.0 if reference else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric("Illustrative output estimate", f"{insight_output:,.1f} W")
    m2.metric("Loss-adjusted rating reference", f"{reference:,.1f} W")
    m3.metric("Relative estimate", f"{relative:,.1f}%")
    st.markdown("#### Generated insights")
    if insight_irr < 200:
        st.info("Very low sunlight input is the largest limitation in this example.")
    elif insight_irr < 500:
        st.info("Sunlight input is below the 1000 W/m² reference and limits the estimate.")
    else:
        st.success("The selected irradiance is relatively strong for this illustrative scenario.")
    if insight_temp > 45:
        st.warning("The selected high panel temperature reduces output under the chosen coefficient assumption.")
    elif insight_temp > 25:
        st.info("Temperature above 25°C applies a temperature adjustment in this model.")
    else:
        st.info("At or below 25°C, this simplified model applies no temperature penalty.")
    if insight_loss >= 25:
        st.warning("The selected loss allowance is comparatively high and reduces the estimate substantially.")
    elif insight_loss > 0:
        st.info("The estimate includes the selected system-loss allowance.")
    else:
        st.warning("No system losses are assumed; actual systems typically have some losses.")
    st.markdown("#### Suggested demonstration steps")
    st.write("- Compare different irradiance values while keeping other inputs unchanged.")
    st.write("- If measured data is available, compare it with estimates at matching conditions.")
    st.write("- Record all assumptions alongside results for the exhibition.")
    st.caption("This transparent rule engine is educational only. It does not diagnose faults, validate real performance, or provide design/safety guidance.")


# ---------------------- SIMULATION LAB ----------------------
with tab_lab:
    st.markdown("### 🔬 Solar AI Simulation Laboratory")
    st.write("Explore how changing environmental assumptions affects an illustrative solar-output estimate. These are simulations, not measurements.")
    lab_c1, lab_c2, lab_c3 = st.columns(3)
    with lab_c1:
        lab_capacity = st.number_input("Rated system capacity (W)", 100, 20000, 1000, 100, key="lab_capacity")
        lab_irr = st.slider("Irradiance (W/m²)", 0, 1200, 650, key="lab_irr")
    with lab_c2:
        lab_temp = st.slider("Panel temperature (°C)", -10, 90, 35, key="lab_temp")
        lab_cloud = st.slider("Cloud cover (%)", 0, 100, 30, key="lab_cloud")
    with lab_c3:
        lab_eff = st.slider("System efficiency / derating factor (%)", 10, 100, 85, key="lab_eff")
        lab_loss = st.slider("Additional losses (%)", 0, 50, 10, key="lab_loss")
    lab_factor = max(0.0, (lab_irr / 1000.0) * (1 - lab_cloud / 100.0 * 0.25) * (1 - lab_loss / 100.0) * (lab_eff / 100.0) * max(0.0, 1 - max(0, lab_temp - 25) * 0.004))
    lab_est = lab_capacity * lab_factor
    lm1, lm2 = st.columns(2)
    lm1.metric("Illustrative simulated output", f"{lab_est:,.1f} W")
    lm2.metric("Capacity-relative output", f"{lab_factor*100:.1f}%")
    st.markdown("#### Experiment: change one variable")
    variable = st.selectbox("Variable to sweep", ["Irradiance", "Temperature", "Cloud cover"], key="lab_sweep")
    points = []
    if variable == "Irradiance":
        values = np.arange(0, 1201, 100)
        for v in values:
            factor = max(0.0, (v / 1000.0) * (1 - lab_cloud / 100.0 * 0.25) * (1-lab_loss/100.0) * (lab_eff/100.0) * max(0.0, 1-max(0,lab_temp-25)*0.004))
            points.append((v, lab_capacity*factor))
        x_label = "Irradiance (W/m²)"
    elif variable == "Temperature":
        values = np.arange(-10, 91, 5)
        for v in values:
            factor = max(0.0, (lab_irr/1000.0) * (1-lab_cloud/100.0*0.25) * (1-lab_loss/100.0) * (lab_eff/100.0) * max(0.0, 1-max(0,v-25)*0.004))
            points.append((v, lab_capacity*factor))
        x_label = "Temperature (°C)"
    else:
        values = np.arange(0, 101, 5)
        for v in values:
            factor = max(0.0, (lab_irr/1000.0) * (1-v/100.0*0.25) * (1-lab_loss/100.0) * (lab_eff/100.0) * max(0.0, 1-max(0,lab_temp-25)*0.004))
            points.append((v, lab_capacity*factor))
        x_label = "Cloud cover (%)"
    lab_df = pd.DataFrame(points, columns=[x_label, "Simulated output (W)"])
    fig_lab = px.line(lab_df, x=x_label, y="Simulated output (W)", markers=True, title=f"Illustrative output versus {variable.lower()}")
    fig_lab.update_layout(paper_bgcolor="#07111f", plot_bgcolor="#07111f", font_color="#d9efff", xaxis=dict(gridcolor="#1a3046"), yaxis=dict(gridcolor="#1a3046"))
    st.plotly_chart(fig_lab, use_container_width=True)
    st.download_button("📥 Download experiment data (CSV)", lab_df.to_csv(index=False).encode("utf-8"), "solar_simulation_lab.csv", "text/csv", key="lab_download")
    st.caption("Educational simulation only. The simplified relationships are not a calibrated PV model and must not be used for equipment sizing or safety decisions.")


# ---------------------- EXPERIMENT REPORT BUILDER (UPGRADE 18) ----------------------
with tab_experiment_report:
    st.markdown("### 🧾 Solar AI Experiment Report Builder")
    st.caption("Build an exhibition-ready summary from current simulation values. Outputs are illustrative, not validated measurements.")
    exp_title = st.text_input("Experiment title", "Effect of weather conditions on solar output", key="exp_report_title")
    exp_notes = st.text_area("Experiment observations / notes", "", key="exp_report_notes", placeholder="Describe what you changed and what you observed.")
    report_builder_text = f"""SOLAR AI — EXPERIMENT REPORT
================================
Experiment: {exp_title}

Simulation inputs:
- Irradiance: {irradiance} W/m²
- Ambient temperature: {temperature} °C
- Cloud cover: {cloud_cover}%
- Panel area: {area} m²
- Efficiency: {efficiency}%
- Panel rating: {panel_watts} W × {panel_count} = {total_capacity:.1f} W
- Assumed system losses: {system_losses_pct:.1f}%

Estimated outputs (illustrative):
- ML estimate: {predicted_power:.2f} W
- Physics estimate: {physics_power:.2f} W
- Rated-panel estimate: {rated_power:.2f} W
- Estimated daily energy: {estimated_energy:.3f} kWh

Observations / notes:
{exp_notes if exp_notes.strip() else 'No additional observations entered.'}

Method and limitations:
The machine-learning model was trained on synthetic demonstration data and has not been validated against real panel readings.
Physics estimates use simplified assumptions. This report is for educational demonstration only, not engineering decisions.

Technology: Python, Streamlit, Pandas, NumPy, Plotly, Scikit-learn.
"""
    st.text_area("Generated report preview", report_builder_text, height=400, key="exp_report_preview")
    st.download_button("📄 Download experiment report (.txt)", report_builder_text, file_name="solar_ai_experiment_report.txt", mime="text/plain", key="exp_report_download")
    st.download_button("📊 Download current inputs and outputs (.csv)", pd.DataFrame([
        {"irradiance_w_m2": irradiance, "temperature_c": temperature, "cloud_cover_pct": cloud_cover,
         "panel_area_m2": area, "efficiency_pct": efficiency, "panel_watts": panel_watts,
         "panel_count": panel_count, "total_capacity_w": total_capacity, "system_losses_pct": system_losses_pct,
         "ml_predicted_power_w": predicted_power, "physics_estimate_w": physics_power,
         "rated_panel_estimate_w": rated_power, "estimated_daily_energy_kwh": estimated_energy}
    ]).to_csv(index=False).encode("utf-8"), file_name="solar_ai_experiment_summary.csv", mime="text/csv", key="exp_report_csv")
    st.info("The report combines selected simulation settings and estimated outputs. It does not certify or verify system performance.")


with tab_scientific_comparison:
    st.markdown("### 🔍 Solar AI Scientific Comparison Engine")
    st.caption("Compare illustrative scenarios using the same panel area and efficiency assumptions. Results are estimates, not measured data.")
    st.markdown("#### Scenario settings")
    sc1, sc2 = st.columns(2)
    with sc1:
        base_irr = st.slider("Reference irradiance (W/m²)", 0, 1200, int(max(0,min(1200,irradiance))), 25, key="cmp_base_irr")
        base_temp = st.slider("Reference temperature (°C)", -10, 65, int(max(-10,min(65,temperature))), 1, key="cmp_base_temp")
    with sc2:
        low_irr = st.slider("Comparison irradiance (W/m²)", 0, 1200, int(max(0,min(1200,irradiance*0.55))), 25, key="cmp_low_irr")
        compare_temp = st.slider("Comparison temperature (°C)", -10, 65, int(max(-10,min(65,temperature+10))), 1, key="cmp_temp")
    scenarios = [
        ("Reference", base_irr, base_temp),
        ("Lower sunlight", low_irr, base_temp),
        ("Higher temperature", base_irr, compare_temp),
        ("Combined change", low_irr, compare_temp),
    ]
    rows=[]
    for label, ir, tp in scenarios:
        try:
            ml=float(get_prediction(ir,tp,cloud_cover,area,efficiency))
        except Exception:
            ml=float(predicted_power)
        ph=float(max(0,area*(ir/1000.0)*(efficiency/100.0)*1000.0*(1-system_losses_pct/100.0)))
        rows.append({"Scenario":label,"Irradiance (W/m²)":ir,"Temperature (°C)":tp,"ML estimate (W)":ml,"Simplified physics estimate (W)":ph})
    cmp_df=pd.DataFrame(rows)
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)
    fig_cmp=px.bar(cmp_df, x="Scenario", y=["ML estimate (W)","Simplified physics estimate (W)"], barmode="group", title="Estimated output by scenario")
    st.plotly_chart(fig_cmp, use_container_width=True)
    ref=float(cmp_df.loc[0,"ML estimate (W)"])
    st.markdown("#### Comparison observations")
    for _, row in cmp_df.iloc[1:].iterrows():
        delta=float(row["ML estimate (W)"])-ref
        pct=(delta/ref*100) if ref>0 else None
        if pct is None:
            st.info(f"{row['Scenario']}: reference estimate is zero, so a percentage comparison is not meaningful.")
        else:
            st.info(f"{row['Scenario']}: ML estimate changes by {delta:+.1f} W ({pct:+.1f}%) relative to the Reference scenario. This is a model comparison, not a real measurement.")
    st.download_button("⬇️ Export comparison CSV", cmp_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_scientific_comparison.csv", mime="text/csv", key="cmp_export")
    st.warning("The ML model uses synthetic training data. The physics comparison is simplified and does not account for every real-world factor. This tool is educational only.")


with tab_live_sensor:
    st.markdown("### 📡 Live Sensor Center")
    st.caption("Optional USB serial reader for educational sensor data. Use only a safely assembled, adult-supervised low-voltage setup.")
    st.info("Expected serial data format: one CSV line per reading, containing lux and temperature values, e.g. 450,28.5 (header row optional). This tab does not provide electrical wiring instructions.")
    sensor_col1, sensor_col2 = st.columns(2)
    with sensor_col1:
        port_name = st.text_input("Serial port", placeholder="e.g. COM3", key="sensor_port")
        baud_rate = st.selectbox("Baud rate", [9600, 115200], index=0, key="sensor_baud")
    with sensor_col2:
        st.write("Install optional reader library in your project environment:")
        st.code("pip install pyserial", language="bash")
        st.caption("Port names vary by computer and board.")
    if st.button("📥 Read one sensor snapshot", key="sensor_read_button"):
        if not port_name.strip():
            st.warning("Enter a serial port name first.")
        else:
            try:
                import serial
                import time
                with serial.Serial(port_name.strip(), int(baud_rate), timeout=2) as ser:
                    ser.reset_input_buffer()
                    raw_line = ser.readline().decode("utf-8", errors="replace").strip()
                st.session_state["sensor_last_raw"] = raw_line
                parts = [p.strip() for p in raw_line.split(",")]
                if len(parts) >= 2:
                    try:
                        lux_value = float(parts[0])
                        temp_value = float(parts[1])
                        st.session_state["sensor_last_values"] = {"Light intensity (lux)": lux_value, "Temperature (°C)": temp_value}
                        st.session_state.setdefault("sensor_log", []).append({"Timestamp": pd.Timestamp.now(), "Light intensity (lux)": lux_value, "Temperature (°C)": temp_value})
                    except ValueError:
                        st.warning("The received line was not numeric CSV data.")
                else:
                    st.warning("Expected two comma-separated values: lux,temperature")
            except ImportError:
                st.error("pyserial is not installed. Install it using the command shown above.")
            except Exception as err:
                st.error(f"Could not read the port: {err}")
    if st.session_state.get("sensor_last_values"):
        vals = st.session_state["sensor_last_values"]
        m1, m2 = st.columns(2)
        m1.metric("Light intensity", f"{vals['Light intensity (lux)']:,.1f} lux")
        m2.metric("Temperature", f"{vals['Temperature (°C)']:.1f} °C")
        st.caption("These are reported sensor readings, not independently validated measurements.")
    if st.session_state.get("sensor_last_raw"):
        st.write("Last raw line:", st.session_state["sensor_last_raw"])
    if st.session_state.get("sensor_log"):
        log_df = pd.DataFrame(st.session_state["sensor_log"])
        st.dataframe(log_df, use_container_width=True)
        st.download_button("⬇️ Download sensor log CSV", log_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_sensor_log.csv", mime="text/csv", key="sensor_log_export")
        chart = px.line(log_df, x="Timestamp", y=["Light intensity (lux)", "Temperature (°C)"], title="Sensor reading history")
        st.plotly_chart(chart, use_container_width=True)
    st.warning("This feature is integrated but not tested with hardware. Sensor values and prediction comparisons should be treated as demonstration data until checked against appropriate instruments.")


# ---------------------- UPGRADE 26: SENSOR-TO-POWER ESTIMATOR ----------------------
with tab_sensor_prediction:
    st.markdown("### ⚡ Sensor-to-Power Estimator")
    st.caption("Educational estimate using entered light and temperature readings. Lux-to-irradiance conversion is approximate.")
    sp1, sp2, sp3 = st.columns(3)
    with sp1:
        lux_input = st.number_input("Light reading (lux)", min_value=0.0, value=50000.0, step=1000.0, key="sp_lux")
        conversion = st.number_input("Approximate conversion factor (W/m² per lux)", min_value=0.0001, max_value=0.1, value=0.007, step=0.0001, format="%.4f", key="sp_conversion")
    with sp2:
        temp_input = st.number_input("Ambient temperature (°C)", min_value=-20.0, max_value=80.0, value=30.0, step=0.5, key="sp_temp")
        area_input = st.number_input("Panel area (m²)", min_value=0.01, max_value=20.0, value=0.5, step=0.05, key="sp_area")
    with sp3:
        eff_input = st.number_input("Panel efficiency (%)", min_value=1.0, max_value=40.0, value=18.0, step=1.0, key="sp_eff")
        loss_input = st.slider("Estimated system losses (%)", 0, 40, 14, key="sp_loss")
    irradiance_est = min(1200.0, max(0.0, lux_input * conversion))
    st.metric("Estimated solar irradiance", f"{irradiance_est:,.1f} W/m²")
    physics_est, cell_temp_est = physics_solar_power(irradiance_est, temp_input, area_input, eff_input, system_losses=loss_input/100.0)
    rated_est, rated_cell, capacity_est = rated_panel_power(irradiance_est, temp_input, 1000, 1, loss_input, -0.4, 45.0)
    result_cols = st.columns(3)
    result_cols[0].metric("Simplified physics estimate", f"{physics_est:,.1f} W")
    result_cols[1].metric("Estimated cell temperature", f"{cell_temp_est:.1f} °C")
    result_cols[2].metric("1 kW panel-system illustration", f"{rated_est:,.1f} W")
    st.plotly_chart(px.bar(pd.DataFrame({"Estimate": [physics_est, rated_est], "Power (W)": [physics_est, rated_est]}), x="Estimate", y="Power (W)", title="Illustrative output estimates"), use_container_width=True)
    st.info("Lux is not the same as solar irradiance. The conversion factor is a rough configurable assumption and depends on the light source and spectrum. This estimate is not a real panel measurement or a calibrated prediction.")
    if st.button("📥 Save this estimate", key="sp_save"):
        st.session_state.setdefault("sensor_estimate_log", []).append({"Timestamp": pd.Timestamp.now(), "Lux": lux_input, "Temperature (°C)": temp_input, "Estimated irradiance (W/m²)": irradiance_est, "Physics estimate (W)": physics_est, "1kW system estimate (W)": rated_est})
    if st.session_state.get("sensor_estimate_log"):
        estimate_df = pd.DataFrame(st.session_state["sensor_estimate_log"])
        st.dataframe(estimate_df, use_container_width=True)
        st.download_button("⬇️ Download estimates CSV", estimate_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_estimates.csv", mime="text/csv", key="sp_download")



# ---------------------- UPGRADE 27: SENSOR DATA QUALITY CHECKER ----------------------
with tab_quality:
    st.markdown("### 🧪 Sensor Data Quality Checker")
    st.caption("Review stored sensor and estimator readings for missing, invalid, or unusually wide values. This is a basic screening tool, not calibration.")
    quality_sources = []
    if st.session_state.get("sensor_log"):
        q_sensor = pd.DataFrame(st.session_state["sensor_log"]).copy()
        q_sensor["Source"] = "Serial sensor log"
        quality_sources.append(q_sensor)
    if st.session_state.get("sensor_estimate_log"):
        q_est = pd.DataFrame(st.session_state["sensor_estimate_log"]).copy()
        q_est["Source"] = "Estimator log"
        quality_sources.append(q_est)
    if not quality_sources:
        st.info("Save sensor readings or estimator results first. They will appear here during this app session.")
    else:
        combined_quality = pd.concat(quality_sources, ignore_index=True, sort=False)
        st.metric("Stored records", len(combined_quality))
        st.dataframe(combined_quality, use_container_width=True)
        quality_notes = []
        numeric_cols = combined_quality.select_dtypes(include="number").columns.tolist()
        for col in numeric_cols:
            series = combined_quality[col].dropna()
            missing = int(combined_quality[col].isna().sum())
            if missing:
                quality_notes.append(f"{col}: {missing} missing value(s).")
            if len(series):
                if (series < 0).any():
                    quality_notes.append(f"{col}: negative values found; check the input or sensor.")
                if series.nunique() <= 1 and len(series) >= 3:
                    quality_notes.append(f"{col}: repeated identical values; check whether the sensor is updating.")
                if len(series) >= 4:
                    q1, q3 = series.quantile([0.25, 0.75])
                    spread = q3 - q1
                    if spread > 0 and ((series < q1 - 3*spread) | (series > q3 + 3*spread)).any():
                        quality_notes.append(f"{col}: possible outlier(s) detected using a broad IQR screening rule.")
        if quality_notes:
            st.warning("Screening flags")
            for note in quality_notes:
                st.write("•", note)
        else:
            st.success("No basic screening flags found in the numeric columns currently available.")
        st.download_button("⬇️ Download combined quality-review CSV", combined_quality.to_csv(index=False).encode("utf-8"), file_name="solar_ai_quality_review.csv", mime="text/csv", key="quality_review_download")
        st.caption("Flags are prompts for review only. They do not prove that readings are accurate, faulty, or physically impossible.")


# ---------------------- UPGRADE 28: ESTIMATE RANGE EXPLORER ----------------------
with tab_reliability:
    st.markdown("### 📊 Estimate Range Explorer")
    st.caption("Explore an illustrative range around a physics-based estimate. This is NOT a statistical confidence interval or a validated accuracy measure.")
    r1, r2 = st.columns(2)
    with r1:
        range_irr = st.slider("Irradiance (W/m²)", 0, 1200, 700, key="range_irr")
        range_temp = st.slider("Ambient temperature (°C)", -10, 60, 28, key="range_temp")
        range_capacity = st.number_input("Rated panel capacity (W)", min_value=1.0, value=100.0, key="range_capacity")
    with r2:
        range_loss = st.slider("System losses (%)", 0, 40, 14, key="range_loss")
        range_tc = st.number_input("Temperature coefficient (%/°C)", value=-0.4, step=0.05, key="range_tc")
        range_noct = st.number_input("NOCT (°C)", value=45.0, step=1.0, key="range_noct")
    range_est, range_celltemp, range_cap = rated_panel_power(range_irr, range_temp, range_capacity, 1, range_loss, range_tc, range_noct)
    # A deliberately broad illustrative envelope (±20%); not derived from validation data.
    range_low = max(0.0, range_est * 0.80)
    range_high = min(range_cap, range_est * 1.20)
    st.metric("Central estimate", f"{range_est:.1f} W")
    st.metric("Illustrative range", f"{range_low:.1f}–{range_high:.1f} W")
    st.metric("Estimated cell temperature", f"{range_celltemp:.1f} °C")
    range_df = pd.DataFrame({"Estimate type": ["Lower illustrative value", "Central estimate", "Upper illustrative value"], "Power (W)": [range_low, range_est, range_high]})
    st.bar_chart(range_df.set_index("Estimate type"))
    st.download_button("⬇️ Download estimate range CSV", range_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_estimate_range.csv", mime="text/csv", key="estimate_range_download")
    st.info("The ±20% envelope is a teaching visualization only. Actual uncertainty can be larger or smaller; validation with measured data is required.")


# ---------------------- UPGRADE 29: DAILY ENERGY & APPLIANCE MATCH ----------------------
with tab_daily_energy:
    st.markdown("### 🔋 Daily Energy & Appliance Match")
    st.caption("Educational daily-energy estimate and appliance-use comparison. It does not size or certify a real installation.")
    ec1, ec2 = st.columns(2)
    with ec1:
        daily_capacity_kw = st.number_input("Solar system capacity (kW)", min_value=0.1, value=1.0, step=0.1, key="daily_capacity_kw")
        daily_sun_hours = st.slider("Equivalent peak-sun hours per day", 0.0, 10.0, 4.0, 0.25, key="daily_sun_hours")
    with ec2:
        daily_perf = st.slider("Overall performance factor (%)", 10, 100, 75, key="daily_perf")
        daily_use_limit = st.number_input("Target daily usage (kWh)", min_value=0.0, value=2.0, step=0.1, key="daily_usage_target")
    estimated_daily_kwh = daily_capacity_kw * daily_sun_hours * daily_perf / 100
    st.metric("Illustrative daily energy", f"{estimated_daily_kwh:.2f} kWh/day")
    st.metric("Target usage", f"{daily_use_limit:.2f} kWh/day")
    delta_kwh = estimated_daily_kwh - daily_use_limit
    if delta_kwh >= 0:
        st.success(f"Illustrative estimate exceeds target by {delta_kwh:.2f} kWh/day.")
    else:
        st.warning(f"Illustrative estimate is below target by {abs(delta_kwh):.2f} kWh/day.")
    appliances = [
        ("LED lamp", 10), ("Fan", 60), ("Laptop", 65), ("Television", 100),
        ("Phone charger", 10), ("Other appliance", 100)
    ]
    st.markdown("#### Appliance energy worksheet")
    app_rows = []
    for idx, (name, default_w) in enumerate(appliances):
        a1, a2 = st.columns(2)
        with a1:
            watts = st.number_input(f"{name} power (W)", min_value=0, value=default_w, step=5, key=f"daily_w_{idx}")
        with a2:
            hours = st.slider(f"{name} daily use (hours)", 0.0, 24.0, 0.0, 0.5, key=f"daily_h_{idx}")
        app_rows.append({"Appliance": name, "Power (W)": watts, "Hours/day": hours, "Energy (kWh/day)": watts*hours/1000})
    appliance_df = pd.DataFrame(app_rows)
    total_appliance_kwh = float(appliance_df["Energy (kWh/day)"].sum())
    st.metric("Worksheet appliance total", f"{total_appliance_kwh:.2f} kWh/day")
    st.dataframe(appliance_df, use_container_width=True)
    st.bar_chart(appliance_df.set_index("Appliance")["Energy (kWh/day)"])
    summary_df = pd.DataFrame({"Metric": ["Estimated solar energy", "Appliance worksheet total", "Target usage"], "kWh/day": [estimated_daily_kwh, total_appliance_kwh, daily_use_limit]})
    st.download_button("⬇️ Download daily-energy worksheet", appliance_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_appliance_energy.csv", mime="text/csv", key="daily_energy_csv")
    st.download_button("⬇️ Download energy summary", summary_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_daily_energy_summary.csv", mime="text/csv", key="daily_energy_summary_csv")
    st.info("Real output varies with location, season, shading, orientation, system components and weather. This worksheet is a simplified planning illustration.")


# ---------------------- UPGRADE 30: PROJECT AUDIT ----------------------
with tab_audit:
    st.markdown("### 🧰 SOLAR AI Project Audit")
    st.caption("A checklist-style overview of project readiness. It does not run tests or inspect hardware automatically.")
    audit_items = [
        ("Prediction model", "Synthetic-data model; real-world validation remains pending."),
        ("Physics estimator", "Simplified educational estimate; calibration remains pending."),
        ("Weather/API features", "Requires internet and API availability when used."),
        ("CSV measurement workflow", "Requires user-provided readings and careful data review."),
        ("Live sensor interface", "Requires compatible serial hardware, port and format."),
        ("Safety and calibration", "Hardware setup and calibration need adult supervision and independent checks."),
        ("Runtime testing", "Pending explicit permission to launch and test the app."),
    ]
    st.markdown("#### Readiness checklist")
    for title, detail in audit_items:
        st.markdown(f"- **{title}:** {detail}")
    st.warning("This audit is a documentation checklist only; it is not a test report or proof that the app is functioning.")
    audit_df = pd.DataFrame(audit_items, columns=["Area", "Current note"])
    st.dataframe(audit_df, use_container_width=True)
    st.download_button("⬇️ Download project audit checklist", audit_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_project_audit.csv", mime="text/csv", key="solar_ai_audit_csv")


# ---------------------- UPGRADE 31: ENVIRONMENTAL IMPACT ANALYZER ----------------------
with tab_environment:
    st.markdown("### 🌍 Solar Environmental Impact Analyzer")
    st.caption("Illustrative avoided-emissions and equivalency calculations based on estimated solar energy—not verified environmental measurements.")
    env1, env2 = st.columns(2)
    with env1:
        env_energy = st.number_input("Estimated solar energy (kWh)", min_value=0.0, value=float(max(0.0, estimated_energy)), step=0.1, key="env_energy")
        env_factor = st.number_input("Grid emissions factor (kg CO₂/kWh)", min_value=0.0, max_value=5.0, value=0.70, step=0.05, key="env_factor")
    with env2:
        env_days = st.number_input("Period represented (days)", min_value=1, max_value=3650, value=1, step=1, key="env_days")
        env_tree_factor = st.number_input("Illustrative tree-equivalent factor (kg CO₂/year per tree)", min_value=0.0, value=20.0, step=1.0, key="env_tree_factor")
    env_total_energy = env_energy * env_days
    env_co2_kg = env_total_energy * env_factor
    env_co2_tonnes = env_co2_kg / 1000.0
    env_tree_equiv = env_co2_kg / env_tree_factor if env_tree_factor > 0 else 0.0
    st.metric("Estimated solar energy for period", f"{env_total_energy:,.2f} kWh")
    st.metric("Illustrative avoided emissions", f"{env_co2_kg:,.2f} kg CO₂", f"{env_co2_tonnes:.4f} tonnes")
    st.metric("Illustrative tree-equivalent", f"{env_tree_equiv:,.2f} tree-years")
    env_df = pd.DataFrame({
        "Metric": ["Estimated solar energy", "Grid emissions factor", "Illustrative avoided emissions", "Illustrative tree-equivalent"],
        "Value": [env_total_energy, env_factor, env_co2_kg, env_tree_equiv],
        "Unit": ["kWh", "kg CO₂/kWh", "kg CO₂", "tree-years"]
    })
    st.markdown("#### Impact summary")
    st.dataframe(env_df, use_container_width=True, hide_index=True)
    env_chart_df = pd.DataFrame({"Category": ["Energy (kWh)", "Avoided CO₂ (kg)"], "Value": [env_total_energy, env_co2_kg]})
    st.bar_chart(env_chart_df.set_index("Category"))
    st.download_button("⬇️ Download environmental impact CSV", env_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_environmental_impact.csv", mime="text/csv", key="env_impact_download")
    st.info("This uses adjustable illustrative factors. Grid emissions vary by region and time, and the tree-equivalent is a simplified comparison—not a measured or validated environmental claim.")


# ---------------------- UPGRADE 32: SOLAR PERFORMANCE DIAGNOSTICS ----------------------
with tab_diagnostics:
    st.markdown("### 🔧 Solar Performance & Fault Advisor")
    st.caption("Educational screening based on user-entered readings. It cannot confirm physical faults.")
    d1, d2 = st.columns(2)
    with d1:
        diag_rated = st.number_input("Rated panel/system power (W)", min_value=1.0, value=100.0, step=10.0, key="diag_rated")
        diag_voltage = st.number_input("Measured voltage (V)", min_value=0.0, value=0.0, step=0.1, key="diag_voltage")
    with d2:
        diag_current = st.number_input("Measured current (A)", min_value=0.0, value=0.0, step=0.1, key="diag_current")
        diag_expected_pct = st.slider("Expected output fraction under current conditions (%)", min_value=1, max_value=100, value=70, key="diag_expected_pct")
    diag_measured_w = diag_voltage * diag_current
    diag_expected_w = diag_rated * diag_expected_pct / 100.0
    diag_ratio = (diag_measured_w / diag_expected_w * 100.0) if diag_expected_w > 0 else 0.0
    st.metric("Calculated measured power", f"{diag_measured_w:.2f} W", help="Power estimate calculated from entered voltage × current.")
    st.metric("Reference expected power", f"{diag_expected_w:.2f} W")
    diag_findings = []
    diag_advice = []
    if diag_voltage == 0 or diag_current == 0:
        diag_findings.append("One or both entered readings are zero.")
        diag_advice.append("Check that readings were recorded correctly and that the measurement source is operating; ask an adult to review any equipment.")
    elif diag_measured_w < diag_expected_w * 0.5:
        diag_findings.append("Entered power is substantially below the chosen reference level.")
        diag_advice.extend(["Compare readings with a similar time and weather condition.", "Possible influences include shading, cloud cover, temperature, soiling, measurement error, or system limitations.", "Have a qualified adult or technician inspect the system if the low output persists."])
    elif diag_measured_w < diag_expected_w * 0.85:
        diag_findings.append("Entered power is somewhat below the chosen reference level.")
        diag_advice.extend(["Repeat the observation under comparable conditions.", "Review environmental conditions and measurement accuracy before concluding that a fault exists."])
    else:
        diag_findings.append("Entered power is close to or above the chosen reference level.")
        diag_advice.append("This simple comparison does not establish that the panel or system is fault-free.")
    if diag_measured_w > diag_rated:
        diag_findings.append("Entered power exceeds the rated power value; review units and measurements.")
        diag_advice.append("Confirm the rated value and readings with a qualified adult. This tool does not provide electrical safety validation.")
    st.markdown("#### Diagnostic screening")
    for finding in diag_findings:
        st.warning(finding)
    st.markdown("#### Suggested next steps")
    for advice in diag_advice:
        st.write("• " + advice)
    diag_df = pd.DataFrame({"Item": ["Rated power", "Entered voltage", "Entered current", "Calculated power", "Reference power", "Power vs reference (%)"], "Value": [diag_rated, diag_voltage, diag_current, diag_measured_w, diag_expected_w, diag_ratio], "Unit": ["W", "V", "A", "W", "W", "%"]})
    st.markdown("#### Diagnostic report")
    st.dataframe(diag_df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download diagnostic report (CSV)", diag_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_diagnostic_report.csv", mime="text/csv", key="diag_report_download")
    st.info("Educational estimator only. Readings and conclusions are not independently verified. Do not work on electrical connections; measurements and hardware inspection should be handled with adult supervision or a qualified technician.")


# ---------------------- UPGRADE 33: INTELLIGENT MAINTENANCE CENTER ----------------------
with tab_maintenance:
    st.markdown("### 🛠️ Solar AI Maintenance & Monitoring Center")
    st.caption("A planning log and reminder worksheet. It does not remotely monitor hardware or verify maintenance work.")
    m1, m2 = st.columns(2)
    with m1:
        maint_system_name = st.text_input("System / demonstration name", value="Solar AI Exhibition Model", key="maint_system_name")
        maint_date = st.date_input("Observation date", key="maint_date")
        maint_status = st.selectbox("Overall observation", ["Normal observation", "Needs review", "Maintenance planned", "Maintenance completed"], key="maint_status")
    with m2:
        maint_issue = st.selectbox("Area to review", ["No issue noted", "Performance trend", "Weather / shading", "Data / sensor quality", "Panel cleanliness (visual only)", "Documentation", "Other"], key="maint_issue")
        maint_next_date = st.date_input("Suggested review date", key="maint_next_date")
        maint_priority = st.selectbox("Planning priority", ["Routine", "Soon", "Needs adult / technician review"], key="maint_priority")
    maint_notes = st.text_area("Observation notes", placeholder="Describe readings, conditions, or what should be reviewed next.", key="maint_notes")
    maint_actions = {
        "No issue noted": "Continue recording observations under comparable conditions.",
        "Performance trend": "Compare records over time; avoid drawing conclusions from one reading.",
        "Weather / shading": "Record weather and shading context. Do not climb or handle electrical equipment.",
        "Data / sensor quality": "Review units, timestamp, sensor placement documentation and missing values.",
        "Panel cleanliness (visual only)": "Record whether visual inspection suggests dust. Cleaning or physical access must be planned with an adult or qualified professional.",
        "Documentation": "Update the observation log and retain measurement source details.",
        "Other": "Write a clear observation and ask an adult or qualified technician to review if equipment is involved.",
    }
    maint_suggestion = maint_actions.get(maint_issue, "Record observations and review them with an adult.")
    st.markdown("#### Suggested planning action")
    st.info(maint_suggestion)
    maint_record = pd.DataFrame([{
        "System": maint_system_name, "Observation date": str(maint_date), "Status": maint_status,
        "Review area": maint_issue, "Priority": maint_priority, "Suggested review date": str(maint_next_date),
        "Notes": maint_notes, "Planning suggestion": maint_suggestion
    }])
    st.markdown("#### Maintenance record")
    st.dataframe(maint_record, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download maintenance record (CSV)", maint_record.to_csv(index=False).encode("utf-8"), file_name="solar_ai_maintenance_record.csv", mime="text/csv", key="maint_record_download")
    st.warning("This is a manually maintained planning log, not an automated monitoring system. Do not open, touch, clean, repair, or wire electrical equipment yourself; involve a responsible adult or qualified technician.")


# ---------------------- UPGRADE 34: SOLAR AI DATA INTELLIGENCE CENTER ----------------------
with tab_data_intelligence:
    st.markdown("### 🧠 Solar AI Advanced Data Intelligence Center")
    st.caption("Analyze imported measurement records for patterns, summaries, and indicative outliers. This does not validate sensor accuracy or establish causation.")
    intel_file = st.file_uploader("Upload measurement CSV", type=["csv"], key="intel_csv_upload")
    if intel_file is not None:
        try:
            intel_df = pd.read_csv(intel_file)
            st.markdown("#### Dataset preview")
            st.dataframe(intel_df.head(100), use_container_width=True)
            st.write(f"Rows: {len(intel_df)} · Columns: {len(intel_df.columns)}")
            num_cols = intel_df.select_dtypes(include=[np.number]).columns.tolist()
            if num_cols:
                st.markdown("#### Numeric summary")
                st.dataframe(intel_df[num_cols].describe().T, use_container_width=True)
                chosen_col = st.selectbox("Select numeric column for trend/outlier screening", num_cols, key="intel_column")
                vals = pd.to_numeric(intel_df[chosen_col], errors="coerce")
                clean_vals = vals.dropna()
                if len(clean_vals) >= 4:
                    q1, q3 = clean_vals.quantile([0.25, 0.75])
                    iqr = q3 - q1
                    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    flagged = vals[(vals < low) | (vals > high)]
                    st.metric("Indicative outlier count", int(len(flagged)))
                    st.caption(f"Screening range: {low:.3g} to {high:.3g} (IQR method)")
                    if len(flagged):
                        st.dataframe(intel_df.loc[flagged.index], use_container_width=True)
                    trend_df = pd.DataFrame({"Row": np.arange(1, len(vals)+1), chosen_col: vals})
                    st.line_chart(trend_df.set_index("Row"))
                    intel_summary = pd.DataFrame({"Metric": ["Selected column", "Valid observations", "Mean", "Median", "Minimum", "Maximum", "IQR screening lower bound", "IQR screening upper bound", "Indicative outlier count"], "Value": [chosen_col, int(clean_vals.count()), float(clean_vals.mean()), float(clean_vals.median()), float(clean_vals.min()), float(clean_vals.max()), float(low), float(high), int(len(flagged))]})
                    st.download_button("⬇️ Download intelligence summary", intel_summary.to_csv(index=False).encode("utf-8"), file_name="solar_ai_data_intelligence_summary.csv", mime="text/csv", key="intel_summary_download")
                else:
                    st.info("At least four valid numeric values are needed for this simple screening.")
                if len(num_cols) >= 2:
                    st.markdown("#### Correlation overview")
                    st.dataframe(intel_df[num_cols].corr(), use_container_width=True)
                    st.caption("Correlation is descriptive only and does not prove cause-and-effect.")
            else:
                st.info("No numeric columns were found in this CSV.")
        except Exception as intel_error:
            st.error(f"Could not read this CSV: {intel_error}")
    else:
        st.info("Upload a CSV of recorded readings to begin. The analysis stays within this app session; no automated hardware connection is added by this module.")
    st.warning("This analysis is educational. Outlier flags may be normal readings, errors, or unusual conditions. Ask a responsible adult or qualified technician before acting on hardware observations.")


# ---------------------- UPGRADE 35: SMART PREDICTION & DECISION DASHBOARD ----------------------
with tab_smart_dashboard:
    st.markdown("### 🚀 Solar AI Smart Prediction & Decision Dashboard")
    st.caption("A transparent, rule-based dashboard combining the project's current illustrative prediction inputs and estimates. It is not a validated operational controller.")
    smart_cols = st.columns(4)
    smart_cols[0].metric("Predicted power", f"{predicted_power:,.1f} W")
    smart_cols[1].metric("Physics estimate", f"{physics_power:,.1f} W")
    smart_cols[2].metric("Irradiance", f"{irradiance:,.0f} W/m²")
    smart_cols[3].metric("Ambient temperature", f"{temperature:.1f} °C")

    # Estimate agreement is descriptive, not an accuracy score.
    denom = max(abs(predicted_power), abs(physics_power), 1.0)
    gap_pct = abs(predicted_power - physics_power) / denom * 100
    st.markdown("#### Model comparison")
    compare_df = pd.DataFrame({"Estimator": ["ML estimate (synthetic-trained)", "Simplified physics estimate"], "Power (W)": [predicted_power, physics_power]})
    st.bar_chart(compare_df.set_index("Estimator"))
    st.metric("Difference between estimates", f"{gap_pct:.1f}%", help="Relative difference using the larger absolute estimate as the denominator. Not a validation metric.")

    st.markdown("#### Decision summary")
    smart_notes = []
    if irradiance < 200:
        smart_notes.append(("Low sunlight input", "Low irradiance can limit output. Compare measurements at similar sunlight conditions."))
    elif irradiance < 600:
        smart_notes.append(("Moderate sunlight input", "Output may be below a strong-sun reference. Record irradiance alongside power."))
    else:
        smart_notes.append(("Strong sunlight input", "Higher irradiance generally supports greater output; shading and system factors may still matter."))
    if temperature > 35:
        smart_notes.append(("Warm conditions", "High ambient temperature may affect panel performance. Treat the estimate as approximate."))
    if gap_pct >= 25:
        smart_notes.append(("Estimator disagreement", "The ML and physics estimates differ substantially. Review assumptions and input data quality."))
    else:
        smart_notes.append(("Estimates broadly similar", "The estimates are relatively close for these inputs, but this does not confirm actual performance."))
    for title, note in smart_notes:
        st.markdown(f"**{title}:** {note}")

    smart_df = pd.DataFrame([{ "Observation": title, "Explanation": note } for title, note in smart_notes])
    st.dataframe(smart_df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download dashboard decision summary (CSV)", smart_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_smart_decision_summary.csv", mime="text/csv", key="smart_dashboard_download")
    st.warning("This dashboard is a demonstration aid. The ML model uses synthetic training data and the physics model is simplified. It does not control hardware or make safety-critical decisions.")


# Upgrade 36 — Smart Alert & Anomaly Detection Center
with tab_alerts:
    st.header("🚨 Smart Alert & Anomaly Detection Center")
    st.caption("Rule-based alerts from manually entered observations. Not a hardware safety system.")
    a_col1, a_col2 = st.columns(2)
    with a_col1:
        alert_power = st.number_input("Observed power (W)", min_value=0.0, value=0.0, step=1.0, key="alert_power_input")
        reference_power = st.number_input("Reference power (W)", min_value=0.0, value=100.0, step=5.0, key="alert_reference_input")
        alert_temp = st.number_input("Panel temperature (°C)", value=25.0, step=1.0, key="alert_temp_input")
    with a_col2:
        alert_irr = st.number_input("Irradiance (W/m²)", min_value=0.0, max_value=1500.0, value=500.0, step=25.0, key="alert_irr_input")
        alert_voltage = st.number_input("Voltage reading (V; optional)", min_value=0.0, value=0.0, step=1.0, key="alert_voltage_input")
        alert_current = st.number_input("Current reading (A; optional)", min_value=0.0, value=0.0, step=0.1, key="alert_current_input")
    threshold = st.slider("Deviation alert threshold (%)", 5, 80, 25, key="alert_threshold")
    alert_notes = []
    if reference_power > 0:
        deviation = (reference_power - alert_power) / reference_power * 100
        if deviation >= threshold:
            alert_notes.append({"Level":"Review", "Alert":f"Observed power is {deviation:.1f}% below reference", "Suggestion":"Compare readings under similar sunlight and temperature; review shading and data quality."})
        elif alert_power > reference_power:
            alert_notes.append({"Level":"Info", "Alert":"Observed power is above reference", "Suggestion":"Confirm that reference conditions and measurement units match."})
        else:
            alert_notes.append({"Level":"Info", "Alert":"Power is within the selected deviation threshold", "Suggestion":"Continue recording comparable observations."})
    if alert_temp >= 45:
        alert_notes.append({"Level":"Caution", "Alert":"High temperature entered", "Suggestion":"Avoid touching the panel or electrical components; allow cooling and seek adult supervision."})
    elif alert_temp >= 35:
        alert_notes.append({"Level":"Info", "Alert":"Warm temperature entered", "Suggestion":"Temperature can influence output; compare measurements across conditions."})
    if alert_irr < 150:
        alert_notes.append({"Level":"Info", "Alert":"Low irradiance entered", "Suggestion":"Low sunlight may explain low output. Avoid comparing with bright-sun readings."})
    if alert_voltage > 0 and alert_current > 0:
        calc_w = alert_voltage * alert_current
        alert_notes.append({"Level":"Info", "Alert":f"V × I calculation: {calc_w:.2f} W", "Suggestion":"This simplified calculation does not account for measurement or system losses."})
    if not alert_notes:
        alert_notes.append({"Level":"Info", "Alert":"No rule-based alert for current entries", "Suggestion":"Keep a record and compare measurements under similar conditions."})
    alert_df = pd.DataFrame(alert_notes)
    st.subheader("Alert summary")
    for _, row in alert_df.iterrows():
        if row["Level"] == "Caution": st.warning(f"{row['Alert']} — {row['Suggestion']}")
        elif row["Level"] == "Review": st.warning(f"{row['Alert']} — {row['Suggestion']}")
        else: st.info(f"{row['Alert']} — {row['Suggestion']}")
    st.dataframe(alert_df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download alerts (CSV)", alert_df.to_csv(index=False).encode("utf-8"), file_name="solar_ai_alert_summary.csv", mime="text/csv", key="alert_summary_download")
    st.warning("Alerts are rule-based educational hints, not fault diagnosis or safety advice. Do not open, repair, or wire solar electrical equipment yourself; seek adult supervision.")
