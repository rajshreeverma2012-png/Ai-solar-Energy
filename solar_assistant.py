"""Rule-based SOLAR AI learning assistant (no generative/cloud AI)."""

def solar_answer(question, irradiance, temperature, cloud_cover,
                 panel_area, efficiency, predicted_power, estimated_daily_energy):
    q = question.lower().strip()

    if any(word in q for word in ["hello", "hi", "hey", "namaste"]):
        return ("Hello! ☀️ I am SOLAR AI Assistant. Ask about the solar estimate, weather, "
                "panel specifications, measurements, or the science behind solar energy.")

    if any(word in q for word in ["real", "sensor", "measure", "actual", "hardware"]):
        return ("This software currently estimates output; it does not automatically read a physical panel. "
                "Measured records can be imported in System Status as a CSV with voltage_v and current_a columns. "
                "Measured power is calculated as voltage × current. Hardware connections and electrical installation "
                "should be handled with appropriate supervision and qualified help.")

    if any(word in q for word in ["current", "today", "my prediction", "output", "power", "generation"]):
        return (f"The synthetic-trained model currently estimates about {predicted_power:.2f} kW. "
                f"The illustrative daily-energy estimate is {estimated_daily_energy:.2f} kWh. "
                f"Inputs: irradiance {irradiance} W/m², temperature {temperature}°C, "
                f"cloud cover {cloud_cover}%, panel area {panel_area:.1f} m² and efficiency {efficiency}%. "
                "This is an estimate, not live panel measurement.")

    if any(word in q for word in ["low", "less", "reduce", "reduced", "why"]):
        reasons = []
        if irradiance < 500:
            reasons.append("irradiance is relatively low")
        if cloud_cover > 50:
            reasons.append("cloud cover is high and may reduce available sunlight")
        if temperature > 35:
            reasons.append("higher temperatures can reduce cell efficiency")
        if efficiency < 15:
            reasons.append("the selected efficiency assumption is low")
        if not reasons:
            reasons.append("the output depends on inputs, panel characteristics and model assumptions")
        return ("Possible reasons for lower output: " + "; ".join(reasons) + ". Shade, orientation, dust, "
                "panel temperature and equipment conditions also affect real systems.")

    if any(word in q for word in ["cloud", "cloudy", "rain"]):
        return (f"Cloud cover is set to {cloud_cover}%. Clouds can reduce sunlight reaching a panel. "
                "Rainy or cloudy weather can still produce electricity when light is available. "
                "The physics calculation uses irradiance directly; cloud cover is contextual information.")

    if any(word in q for word in ["temperature", "hot", "heat"]):
        return (f"The ambient temperature input is {temperature}°C. Solar cells can become less efficient "
                "as their operating temperature rises. Ambient temperature is not the same as cell temperature; "
                "the rated-panel estimate uses a simplified NOCT approximation.")

    if any(word in q for word in ["efficiency", "panel", "area", "rated", "capacity"]):
        return (f"This simulation uses panel area {panel_area:.1f} m² and efficiency {efficiency}%. "
                "Area and efficiency affect the area-based estimate. A rated-panel model also uses panel wattage, "
                "panel quantity, NOCT, temperature coefficient and system-loss assumptions. Real output also "
                "depends on orientation, shade and equipment.")

    if any(word in q for word in ["solar energy", "solar", "sun", "how does"]):
        return ("Solar panels convert sunlight into electricity using photovoltaic cells. "
                "Light interacting with the cells enables electrical current. Output varies with sunlight, "
                "temperature, shade, panel characteristics and system design.")

    if any(word in q for word in ["save", "saving", "tips", "improve", "increase"]):
        return ("Learning tips: compare conditions consistently, consider avoidable shading, and follow "
                "manufacturer maintenance guidance. Ask a qualified technician or supervising adult about "
                "real installation or electrical equipment.")

    if any(word in q for word in ["forecast", "graph", "peak", "hour"]):
        return ("The hourly forecast is based on weather forecast values when fetched. Estimated power is "
                "calculated from forecast irradiance and temperature, and hourly energy assumes each value "
                "represents a one-hour interval. It is not measured panel output.")

    return ("I can explain solar energy, estimated output, weather, temperature, panel area, efficiency, "
            "rated-panel specifications, forecast graphs, and how to import measurement records. "
            "Try asking: 'Why is output low?' or 'How can SOLAR AI use real measurements?'")
