# ✈️ Flight Price Prediction — Linear Regression

Predicting flight ticket prices using historical flight data with a Linear Regression model.

## 📌 Overview

This project builds a regression model to predict flight prices based on features like airline, route, duration, number of stops, and journey date/time. The dataset contains 10,683 flight records with details such as airline, source, destination, route, departure/arrival time, duration, and number of stops.

## 📊 Dataset

- **Source**: Flight Price Prediction dataset (Kaggle)
- **Records**: 10,683 flights
- **Target**: `Price`
- **Features**: Airline, Date_of_Journey, Source, Destination, Route, Dep_Time, Arrival_Time, Duration, Total_Stops, Additional_Info

## 🛠️ Workflow

1. **Data Inspection** — shape, dtypes, describe, info
2. **Data Cleaning** — handled 1 missing row, checked duplicates and outliers
3. **Data Analytics** — groupby, pivot tables, value counts
4. **EDA** — univariate, bivariate, and multivariate analysis
5. **Encoding** — ordinal encoding for `Total_Stops`, one-hot encoding for nominal categorical columns
6. **Feature Engineering** — extracted `Journey_Day`, `Journey_Month`, `Dep_Hour`, `Dep_Minute`, `Arrival_Hour`, `Arrival_Minute`, and `Duration_Minutes` from raw date/time/duration text columns; dropped redundant `Route` column
7. **Feature Selection** — used `f_regression` and correlation analysis to evaluate feature importance
8. **Train-Test Split & Scaling** — 80/20 split, `StandardScaler`
9. **Model Training** — Linear Regression

## 📈 Results

| Metric | Train | Test |
|---|---|---|
| R² Score | 0.69 | 0.66 |
| MAE | ~1950 | ~2000 |
| RMSE | ~2800 | ~2950 |

- Train and Test scores are close, indicating **no overfitting**.
- The moderate R² indicates **underfitting** — Linear Regression, being a linear model, cannot fully capture the non-linear relationships and complex feature interactions present in flight pricing (e.g., how airline, route, season, and stops interact together to affect price).
- Dropping statistically "weak" features (via correlation-based filtering) actually **reduced** performance — showing the limits of purely linear feature-selection methods before a linear model.

## 🚀 Future Improvements

- Try non-linear models like Random Forest Regressor or XGBoost (typically R² 0.75+ on this dataset)
- Perform k-fold cross-validation to confirm score stability
- Residual analysis to identify where the model struggles most

## 🧰 Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
