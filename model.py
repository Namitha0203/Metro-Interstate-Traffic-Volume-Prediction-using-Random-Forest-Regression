# ============================================================
#   Metro Interstate Traffic Volume Prediction
#   Model Training & Saving Script
# ============================================================

# ---------------------------
# 1. Import Libraries
# ---------------------------
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# ---------------------------
# 2. Load Dataset
# ---------------------------
df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")
print("Dataset loaded. Shape:", df.shape)

# ---------------------------
# 3. Data Cleaning
# ---------------------------

# Remove duplicates
df.drop_duplicates(inplace=True)

# Fill missing holiday values
df['holiday'].fillna('No Holiday', inplace=True)

# ---------------------------
# 4. Feature Engineering
# ---------------------------

# Convert date_time to datetime
df['date_time'] = pd.to_datetime(df['date_time'])

# Extract time features
df['year']        = df['date_time'].dt.year
df['month']       = df['date_time'].dt.month
df['day']         = df['date_time'].dt.day
df['hour']        = df['date_time'].dt.hour
df['day_of_week'] = df['date_time'].dt.dayofweek   # 0=Monday, 6=Sunday

# Drop unnecessary columns
df.drop(columns=['is_weekend', 'date_time', 'day_name'], inplace=True, errors='ignore')

# ---------------------------
# 5. Outlier Treatment
# ---------------------------

# Temperature outliers (IQR method)
q1, q3 = np.percentile(df['temp'].dropna(), [25, 75])
IQR = q3 - q1
lower_limit = q1 - 1.5 * IQR
upper_limit = q3 + 1.5 * IQR
df['temp'] = np.where(df['temp'] > upper_limit, upper_limit, df['temp'])
df['temp'] = np.where(df['temp'] < lower_limit, lower_limit, df['temp'])

# Rain outliers (practical threshold)
practical_limit = 100
df['rain_1h'] = np.where(df['rain_1h'] > practical_limit,
                          df['rain_1h'].median(),
                          df['rain_1h'])

# ---------------------------
# 6. Encoding Categorical Columns
# ---------------------------
le = LabelEncoder()

df['holiday']             = le.fit_transform(df['holiday'])
df['weather_description'] = le.fit_transform(df['weather_description'])
df = pd.get_dummies(df, columns=['weather_main'], drop_first=True)

# ---------------------------
# 7. Define Features & Target
# ---------------------------
x = df.drop(columns=['traffic_volume'])
y = df['traffic_volume']

# Save feature column names (needed for Flask prediction)
feature_columns = x.columns.tolist()
with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)
print("Feature columns saved.")

# ---------------------------
# 8. Scaling
# ---------------------------
sc = StandardScaler()
x_scaled = sc.fit_transform(x)

# Save the scaler (needed for Flask prediction)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(sc, f)
print("Scaler saved.")

# ---------------------------
# 9. Train-Test Split
# ---------------------------
x_train, x_test, y_train, y_test = train_test_split(
    x_scaled, y, test_size=0.2, random_state=42
)

# ---------------------------
# 10. Train Random Forest Model
# ---------------------------
print("\nTraining Random Forest model...")
rf_model = RandomForestRegressor(random_state=42)
rf_model.fit(x_train, y_train)

# ---------------------------
# 11. Evaluate Model
# ---------------------------
y_pred = rf_model.predict(x_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print("\n===== Random Forest Results =====")
print(f"  MAE  : {mae:.2f}")
print(f"  RMSE : {rmse:.2f}")
print(f"  R²   : {r2:.4f}")

# ---------------------------
# 12. Save the Model
# ---------------------------
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("\nModel saved as rf_model.pkl")
