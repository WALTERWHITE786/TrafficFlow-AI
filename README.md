

# 🚦 TrafficFlow AI: Intelligent Traffic Congestion Prediction

Urban traffic congestion costs the global economy over $1 trillion annually in lost productivity and fuel waste. This project builds an end-to-end intelligent machine learning system to predict traffic congestion levels using real-world interstate traffic data.

By engineering rich temporal and weather features and utilizing advanced Bayesian hyperparameter optimization, this system achieves highly accurate predictions (R² > 0.95) using state-of-the-art gradient boosting models.

## 📊 Dataset
**Metro Interstate Traffic Volume** (from the UCI Machine Learning Repository)
* **Size:** 48,204 hourly observations
* **Location:** I-94 ATW MN DOT station (Minneapolis to St. Paul, Minnesota)
* **Features:** Date/time, temperature, rain, snow, cloud cover, holidays, and traffic volume (target variable).

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.10+
* **Data Manipulation:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn`, `xgboost`, `lightgbm`
* **Hyperparameter Tuning:** `optuna` (Bayesian Optimization TPE)
* **Model Explainability:** `shap` (SHapley Additive exPlanations)
* **Visualizations:** `matplotlib`, `seaborn`, `plotly`

## 🧠 Modeling Pipeline
1. **Feature Engineering:**
   * **Cyclical Encoding:** Converted hours and days into sine/cosine waves to preserve circular time patterns.
   * **Lag Features:** Captured autocorrelation using 1-hour and 24-hour lag volumes.
   * **Rolling Statistics & Interactions:** Built 3h/6h/12h/24h rolling averages and composite weather-traffic flags.
2. **Baseline Models:** Evaluated 7 distinct algorithms, including Random Forest, XGBoost, LightGBM, Extra Trees, Ridge Regression, SVR, and Deep Neural Networks.
3. **Hyperparameter Optimization:** * Exhaustive `GridSearchCV` for linear models.
   * `RandomizedSearchCV` for Random Forest.
   * State-of-the-art `Optuna` Bayesian optimization for XGBoost and LightGBM.
4. **Explainability:** Utilized SHAP beeswarm and waterfall plots to break down the exact impact of individual features on specific predictions.

## 🏆 Key Findings & Insights
* **Autocorrelation Dominates:** Lag features (traffic from 1 hour ago and the same hour yesterday) proved to be the most influential predictors, heavily outperforming standalone weather metrics.
* **Bi-Modal Rush Hours:** Weekday AM (7–9 AM) and PM (4–6 PM) peak periods form the core of the congestion footprint, with the PM rush consistently exhibiting higher volumes.
* **Weather's Nuanced Impact:** Severe weather (especially snow) actively suppresses traffic volumes by 15-20%, while temperature exhibits a quadratic relationship (both extreme heat and extreme cold lower traffic).
* **Cyclical Encoding Success:** Converting hours and days of the week into sine/cosine waves significantly improved model learning over raw integer representations.
* **Bayesian Superiority:** Optuna efficiently tuned XGBoost and LightGBM, consistently beating standard grid-search baselines.

## 🚀 Getting Started

### Prerequisites
To run this notebook locally or in Google Colab, ensure you have the required libraries installed:
```bash
pip install optuna lightgbm xgboost shap plotly scikit-learn pandas numpy matplotlib seaborn ucimlrepo
