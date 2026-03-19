from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__, template_folder='static/templates', static_folder='static')

# Load the trained model
model = pickle.load(open('rf_model.pkl', 'rb'))
print('Model loaded')

# Load the scaler
scaler = pickle.load(open('scaler.pkl', 'rb'))
print('Scaler loaded')

# Load feature columns
feature_columns = pickle.load(open('feature_columns.pkl', 'rb'))
print('Feature columns loaded')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # ── Get form inputs ──────────────────────────────────────
            holiday             = request.form['holiday']               # e.g. 'No Holiday'
            temp                = float(request.form['temp'])           # e.g. 288.5
            rain_1h             = float(request.form['rain_1h'])        # e.g. 0.0
            snow_1h             = float(request.form['snow_1h'])        # e.g. 0.0
            clouds_all          = int(request.form['clouds_all'])       # e.g. 40
            weather_description = request.form['weather_description']   # e.g. 'scattered clouds'
            weather_main        = request.form['weather_main']          # e.g. 'Clouds'
            year                = int(request.form['year'])             # e.g. 2018
            month               = int(request.form['month'])            # e.g. 7
            day                 = int(request.form['day'])              # e.g. 15
            hour                = int(request.form['hour'])             # e.g. 9
            day_of_week         = int(request.form['day_of_week'])      # 0=Monday, 6=Sunday

            print(holiday, temp, rain_1h, snow_1h, clouds_all,
                  weather_description, weather_main, year, month, day, hour, day_of_week)

            # ── Encode holiday using LabelEncoder categories ──────────
            holiday_categories = [
                'Christmas Day', 'Columbus Day', 'Independence Day',
                'Labor Day', 'Martin Luther King Jr Day', 'Memorial Day',
                'New Years Day', 'No Holiday', 'State Fair',
                'Thanksgiving Day', 'Veterans Day', 'Washingtons Birthday'
            ]
            holiday_val = holiday_categories.index(holiday) if holiday in holiday_categories else holiday_categories.index('No Holiday')

            # ── Encode weather_description using LabelEncoder categories ─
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

            # ── Build input DataFrame matching training columns ────────
            input_dict = {
                'holiday'              : holiday_val,
                'temp'                 : temp,
                'rain_1h'              : rain_1h,
                'snow_1h'              : snow_1h,
                'clouds_all'           : clouds_all,
                'weather_description'  : weather_desc_val,
                'year'                 : year,
                'month'                : month,
                'day'                  : day,
                'hour'                 : hour,
                'day_of_week'          : day_of_week,
            }

            # Add one-hot encoded weather_main columns (drop_first=True was used)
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

            print("Input DataFrame:\n", input_df)

            # ── Scale the input ───────────────────────────────────────
            input_scaled = scaler.transform(input_df)
            print("Scaled input:", input_scaled)

            # ── Predict ───────────────────────────────────────────────
            prediction = model.predict(input_scaled)
            predicted_volume = int(round(prediction[0]))
            print("Prediction:", predicted_volume)

            return render_template('index.html',
                                   prediction_text=f'Predicted Traffic Volume: {predicted_volume} vehicles/hour')

        except Exception as e:
            return render_template('index.html',
                                   prediction_text=f'Error: {str(e)}')


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)