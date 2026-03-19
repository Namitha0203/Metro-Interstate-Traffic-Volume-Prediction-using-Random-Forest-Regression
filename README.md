
# 🚦 Metro Interstate Traffic Volume Prediction

A Machine Learning web application that predicts metro interstate traffic volume using a **Random Forest Regression** model. Built with Python, Flask, and Streamlit.

---

## 📌 Project Overview

Traffic volume prediction is essential for urban planning, road management, and transportation systems. This project uses historical metro interstate traffic data to train a Random Forest Regression model that can accurately predict the number of vehicles per hour based on weather conditions, date, and time.

---

## 📊 Dataset

- **Dataset:** Metro Interstate Traffic Volume
- **Source:** UCI Machine Learning Repository / Kaggle
- **Target Column:** `traffic_volume` (number of vehicles per hour)
- **Total Records:** 48,204 (after cleaning)
- **Features:** Holiday, Temperature, Rain, Snow, Cloud Coverage, Weather Condition, Date & Time

---

## 🧠 Machine Learning Models Compared

| Rank | Model | MAE | RMSE | R² Score |
|---|---|---|---|---|
| 🥇 1 | **Random Forest** | **199.14** | **354.94** | **0.9685** ✅ |
| 🥈 2 | Decision Tree | 248.46 | 493.98 | 0.9390 |
| 🥉 3 | K-Nearest Neighbors | 775.58 | 1087.79 | 0.7040 |
| 4 | Linear Regression | 1600.52 | 1822.59 | 0.1691 |
| 5 | Support Vector Machine | 1655.64 | 1875.76 | 0.1199 |

> ✅ **Random Forest Regression** was selected as the best model with an R² score of **96.85%**

### Detailed Results
```
Model : Linear Regression
  MAE  : 1600.52
  RMSE : 1822.59
  R²   : 0.1691
----------------------------------------
Model : Decision Tree
  MAE  : 248.46
  RMSE : 493.98
  R²   : 0.9390
----------------------------------------
Model : Random Forest
  MAE  : 199.14
  RMSE : 354.94
  R²   : 0.9685
----------------------------------------
Model : Support Vector Machine
  MAE  : 1655.64
  RMSE : 1875.76
  R²   : 0.1199
----------------------------------------
Model : K-Nearest Neighbors
  MAE  : 775.58
  RMSE : 1087.79
  R²   : 0.7040
----------------------------------------

===== MODEL COMPARISON (Sorted by R²) =====
Model                    MAE        RMSE         R²
Random Forest            199.14     354.94       0.9685
Decision Tree            248.46     493.98       0.9390
K-Nearest Neighbors      775.58     1087.79      0.7040
Linear Regression        1600.52    1822.59      0.1691
Support Vector Machine   1655.64    1875.76      0.1199
```

---

## ⚙️ Project Workflow
```
Data Loading → Data Cleaning → EDA → Feature Engineering →
Outlier Treatment → Encoding → Scaling → Model Training →
Model Evaluation → Model Saving → Web Deployment
```

---

## 🗂️ Project Structure
```
Metro-Interstate-Traffic-Volume-Prediction-using-Random-Forest-Regression/
│
├── model.py                         ← Train & save the ML model
├── app.py                           ← Flask web application
├── streamlit_app.py                 ← Streamlit web application
├── rf_model.pkl                     ← Saved Random Forest model (generated after training)
├── scaler.pkl                       ← Saved StandardScaler (generated after training)
├── feature_columns.pkl              ← Saved feature column names (generated after training)
├── Metro_Interstate_Traffic_Volume.csv  ← Dataset (download separately)
│
├── static/
│   └── templates/
│       └── index.html               ← Flask HTML frontend
│
└── README.md
```

---

## 🔧 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Namitha0203/Metro-Interstate-Traffic-Volume-Prediction-using-Random-Forest-Regression.git
cd Metro-Interstate-Traffic-Volume-Prediction-using-Random-Forest-Regression
```

### 2. Install required libraries
```bash
pip install pandas numpy scikit-learn flask streamlit
```

### 3. Download the dataset
Download `Metro_Interstate_Traffic_Volume.csv` from [Kaggle](https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume) and place it in the project root folder.

### 4. Train the model
```bash
python model.py
```
> This will generate `rf_model.pkl`, `scaler.pkl`, and `feature_columns.pkl`

---

## 🚀 Run the Application

### Option 1 — Flask App
```bash
python app.py
```
Open browser → `http://127.0.0.1:5000`

### Option 2 — Streamlit App
```bash
python -m streamlit run streamlit_app.py
```
Open browser → `http://localhost:8501`

---

## 📥 Input Features

| Feature | Description |
|---|---|
| Holiday | Whether it is a public holiday |
| Temperature | Temperature in Kelvin |
| Rain (1h) | Rainfall in the last 1 hour (mm) |
| Snow (1h) | Snowfall in the last 1 hour (mm) |
| Cloud Coverage | Percentage of cloud coverage |
| Weather Main | Main weather category |
| Weather Description | Detailed weather description |
| Year | Year |
| Month | Month (1-12) |
| Day | Day of the month |
| Hour | Hour of the day (0-23) |
| Day of Week | Day of the week (0=Monday, 6=Sunday) |

---

## 📈 Results

- **Model:** Random Forest Regression
- **MAE:** 199.14
- **RMSE:** 354.94
- **R² Score:** 0.9685 **(96.85% accuracy)**

---

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **ML Library:** Scikit-learn
- **Web Framework:** Flask, Streamlit
- **Data Processing:** Pandas, NumPy
- **Frontend:** HTML, CSS, Bootstrap
- **Version Control:** Git & GitHub

---

## 👩‍💻 Author

**Namitha**
- GitHub: [@Namitha0203](https://github.com/Namitha0203)

---

## 📄 License

This project is open source and available for educational purposes.
'@