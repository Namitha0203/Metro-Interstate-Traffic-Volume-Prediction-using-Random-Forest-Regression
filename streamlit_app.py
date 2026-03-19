import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load trained model, scaler and feature columns
model = pickle.load(open('rf_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
feature_columns = pickle.load(open('feature_columns.pkl', 'rb'))

st.set_page_config(page_title="Metro Traffic Volume Prediction")

st.title("Metro Interstate Traffic Volume Prediction")
st.write("Enter the details below to predict the traffic volume:")

# --- Input fields ---
col1, col2 = st.columns(2)

with col1:
    holiday = st.selectbox("Holiday", (
        'No Holiday', 'Christmas Day', 'Columbus Day', 'Independence Day',
        'Labor Day', 'Martin Luther King Jr Day', 'Memorial Day',
        'New Years Day', 'State Fair', 'Thanksgiving Day',
        'Veterans Day', 'Washingtons Birthday'
    ))

    temp = st.text_input("Temperature (Kelvin)", "288.5")
    rain_1h = st.text_input("Rain - last 1 hour (mm)", "0.0")
    snow_1h = st.text_input("Snow - last 1 hour (mm)", "0.0")
    clouds_all = st.text_input("Cloud Coverage (%)", "40")
    weather_main = st.selectbox("Weather Main", (
        'Clear', 'Clouds', 'Drizzle', 'Fog', 'Haze',
        'Mist', 'Rain', 'Smoke', 'Snow', 'Squall', 'Thunderstorm'
    ))

with col2:
    weather_description = st.selectbox("Weather Description", (
        'Sky is Clear', 'few clouds', 'scattered clouds', 'broken clouds',
        'overcast clouds', 'mist', 'fog', 'haze', 'smoke',
        'light rain', 'moderate rain', 'heavy intensity rain', 'very heavy rain',
        'freezing rain', 'drizzle', 'light intensity drizzle', 'heavy intensity drizzle',
        'light snow', 'snow', 'heavy snow', 'sleet', 'shower snow',
        'light shower snow', 'light rain and snow', 'proximity shower rain',
        'proximity thunderstorm', 'proximity thunderstorm with rain',
        'thunderstorm with light rain', 'thunderstorm with rain',
        'thunderstorm with heavy rain', 'thunderstorm with light drizzle',
        'dust', 'SQUALLS'
    ))

    year = st.text_input("Year", "2018")
    month = st.selectbox("Month", (
        ('January', 1), ('February', 2), ('March', 3), ('April', 4),
        ('May', 5), ('June', 6), ('July', 7), ('August', 8),
        ('September', 9), ('October', 10), ('November', 11), ('December', 12)
    ), format_func=lambda x: x[0])

    day = st.text_input("Day", "15")
    hour = st.text_input("Hour (0 - 23)", "9")
    day_of_week = st.selectbox("Day of Week", (
        ('Monday', 0), ('Tuesday', 1), ('Wednesday', 2),
        ('Thursday', 3), ('Friday', 4), ('Saturday', 5), ('Sunday', 6)
    ), format_func=lambda x: x[0])

# --- Prediction ---
try:
    temp = float(temp)
    rain_1h = float(rain_1h)
    snow_1h = float(snow_1h)
    clouds_all = int(clouds_all)
    year = int(year)
    month_val = month[1]
    day = int(day)
    hour = int(hour)
    day_of_week_val = day_of_week[1]

    # Encode holiday
    holiday_categories = [
        'Christmas Day', 'Columbus Day', 'Independence Day',
        'Labor Day', 'Martin Luther King Jr Day', 'Memorial Day',
        'New Years Day', 'No Holiday', 'State Fair',
        'Thanksgiving Day', 'Veterans Day', 'Washingtons Birthday'
    ]
    holiday_val = holiday_categories.index(holiday) if holiday in holiday_categories else holiday_categories.index('No Holiday')

    # Encode weather description
    weather_desc_categories = [
        'SQUALLS', 'Sky is Clear', 'broken clouds', 'drizzle',
        'dust', 'few clouds', 'fog', 'freezing rain', 'haze',
        'heavy intensity drizzle', 'heavy intensity rain',
        'heavy snow', 'light intensity drizzle', 'light rain',
        'light rain and snow', 'light shower snow', 'light snow',
        'mist', 'moderate rain', 'overcast clouds',
        'proximity shower rain', 'proximity thunderstorm',
        'proximity thunderstorm with rain', 'scattered clouds',
        'shower snow', 'sleet', 'smoke', 'snow',
        'thunderstorm with heavy rain', 'thunderstorm with light drizzle',
        'thunderstorm with light rain', 'thunderstorm with rain',
        'very heavy rain'
    ]
    weather_desc_val = weather_desc_categories.index(weather_description) if weather_description in weather_desc_categories else 0

    # Build input dictionary
    input_dict = {
        'holiday'             : holiday_val,
        'temp'                : temp,
        'rain_1h'             : rain_1h,
        'snow_1h'             : snow_1h,
        'clouds_all'          : clouds_all,
        'weather_description' : weather_desc_val,
        'year'                : year,
        'month'               : month_val,
        'day'                 : day,
        'hour'                : hour,
        'day_of_week'         : day_of_week_val,
    }

    # One-hot encode weather_main
    weather_main_options = ['Clouds', 'Drizzle', 'Fog', 'Haze',
                            'Mist', 'Rain', 'Smoke', 'Snow',
                            'Squall', 'Thunderstorm']
    for option in weather_main_options:
        col = f'weather_main_{option}'
        if col in feature_columns:
            input_dict[col] = 1 if weather_main == option else 0

    # Create DataFrame with correct column order
    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    # Scale input
    input_scaled = scaler.transform(input_df)

    if st.button("Predict Traffic Volume"):
        prediction = model.predict(input_scaled)[0]
        st.success(f"Predicted Traffic Volume: {int(round(prediction))} vehicles/hour")

except ValueError:
    st.warning("Please enter valid numeric values for Temperature, Rain, Snow, Clouds, Year, Day and Hour.")