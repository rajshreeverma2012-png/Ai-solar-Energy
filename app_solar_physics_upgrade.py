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
        return max(0.0, float(result))
    except TypeError:
        # Compatibility fallback for model functions with different signatures.
        try:
            result = predict_power(model, irradiance, temperature, cloud_cover, area, efficiency)
            return max(0.0, float(result))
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

st.caption("ML result is trained on synthetic demo data. Physics estimate uses a simplified calculation and real weather inputs when fetched; neither is verified against a physical panel.")

# ---------------------- TABS ----------------------
tab_dashboard, tab_analytics, tab_assistant, tab_exhibition, tab_report, tab_recommendations, tab_showcase, tab_status, tab_forecast = st.tabs(
    ["🏠 Dashboard", "📈 Analytics", "🤖 Solar AI Assistant", "🎓 About Project", "📄 Report Generator", "💡 Recommendations", "🌱 Showcase", "🖥️ System Status", "📅 Forecast"]
)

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
        st.info("Change the sidebar values to explore how simulated conditions affect the prediction.")
        st.markdown("#### Model Comparison")
        comparison_df = pd.DataFrame({
            "Method": ["Synthetic-trained ML", "Simplified physics"],
            "Estimated Power (W)": [predicted_power, physics_power],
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
            "Predicted Power (W)": power,
            "Illustrative Energy (kWh/day)": power * daylight_hours / 1000,
        })
    scenario_df = pd.DataFrame(scenario_rows)
    fig2 = px.bar(scenario_df, x="Scenario", y="Predicted Power (W)", text_auto=".1f")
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
    st.markdown("#### Ask the Solar AI Assistant")
    st.write("Ask a simple question about solar energy, the inputs, or how the project works.")
    question = st.text_input("Your question", placeholder="e.g., How do clouds affect solar power?")
    if st.button("Ask Solar AI", type="primary"):
        if question.strip():
            try:
                answer = solar_answer(question)
                st.markdown("**Answer:**")
                st.write(answer)
            except Exception as exc:
                st.error(f"Assistant issue: {exc}")
        else:
            st.warning("Please type a question first.")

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

Model Output
- ML predicted power (synthetic-trained): {predicted_power:.2f} W
- Simplified physics estimate: {physics_power:.2f} W
- Estimated cell temperature (NOCT approximation): {estimated_cell_temperature:.1f} °C
- Illustrative daily energy (ML estimate): {estimated_energy:.3f} kWh
- Equivalent production-hours assumption: {daylight_hours:.1f} hours

Project Summary
SOLAR AI is an educational science-exhibition demonstration that estimates solar output
from simulated inputs using a machine-learning model.

Important Limitation
The ML model uses synthetic demonstration data and has not been validated against real
solar panel measurements. The physics calculation is simplified (NOCT temperature estimate,
-0.4%/°C temperature coefficient and 14% system-loss assumption) and is not a measured result.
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

**Step 2 — Two estimates:** The app calculates a synthetic-trained ML estimate and a
simplified physics estimate using irradiance, panel area, efficiency, estimated cell temperature,
and an assumed system-loss factor.

**Step 3 — Comparison:** The two outputs are shown side-by-side. The physics calculation
uses assumptions and is not validated against an actual panel.

**Step 4 — Forecast:** If hourly weather is loaded, the app calculates illustrative hourly
solar power and sums hourly estimates into a forecast-day energy estimate.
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
        {"Module": "Physics Estimate", "Purpose": "Irradiance × area × efficiency with temperature and losses", "Type": "Simplified calculation"},
        {"Module": "Analytics", "Purpose": "Scenario and temperature comparisons", "Type": "Illustrative charts"},
        {"Module": "Solar AI Assistant", "Purpose": "Local rule-based answers", "Type": "Offline helper"},
        {"Module": "Recommendations", "Purpose": "Input-based learning tips", "Type": "Rule-based"},
        {"Module": "Report Generator", "Purpose": "Download simulation summary", "Type": "Export"},
        {"Module": "Showcase", "Purpose": "Learning explanation and quiz", "Type": "Education"},
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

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
        forecast_view["Physics Estimate (W)"] = forecast_view.apply(
            lambda row: physics_solar_power(
                row["Solar Radiation (W/m²)"], row["Temperature (°C)"], area, efficiency
            )[0], axis=1
        )
        forecast_view["Estimated Energy per Hour (kWh)"] = forecast_view["Physics Estimate (W)"] / 1000.0
        forecast_day_energy = forecast_view["Estimated Energy per Hour (kWh)"].sum()
        st.metric("Forecast-day energy estimate", f"{forecast_day_energy:.2f} kWh",
                 help="Sum of hourly simplified physics estimates for the selected panel settings. Forecast weather can change.")
        st.caption("Hourly power estimate uses irradiance forecast, ambient temperature, area, efficiency, NOCT approximation, and fixed system-loss assumption.")
        st.markdown("##### Estimated Solar Power from Hourly Forecast")
        forecast_power_chart = px.area(forecast_view, x="Time", y="Physics Estimate (W)")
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

st.markdown("---")
st.caption("SOLAR AI • Student Science Exhibition Project • ML demo + simplified physics estimate")
