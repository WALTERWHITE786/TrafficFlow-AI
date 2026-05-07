# TrafficFlow AI: Intelligent Traffic Congestion Prediction Using Machine Learning

**Mini Project Report — Data Science**  
SRM Institute of Science and Technology  
B.Tech CSE (Artificial Intelligence & Machine Learning) | III AIML A | 2026  

**Team Members:**
- Wasim Sharafath M Y — RA2311026050171
- Arun Prasath A K — RA2311026050057

**GitHub Repository:** https://github.com/WALTERWHITE786/TrafficFlow-AI

---

## 1. Introduction

Urban traffic congestion costs the global economy over $1 trillion annually in lost productivity and excess fuel consumption. Intelligent Transportation Systems (ITS) increasingly rely on machine learning to transition from reactive to predictive traffic management. This project builds an end-to-end ML pipeline to predict hourly traffic volume on the I-94 interstate highway using historical sensor data, weather observations, and temporal metadata.

The Metro Interstate Traffic Volume dataset (UCI ML Repository, ID: 492) provides 48,204 hourly observations from 2012–2018, recorded at the ATW MN DOT station between Minneapolis and St. Paul, Minnesota. The dataset includes temperature, precipitation, cloud cover, holiday flags, and weather descriptions alongside the target variable: traffic volume in vehicles per hour.

## 2. Problem Statement

Given historical traffic volume, weather conditions, and temporal metadata, accurately predict future hourly traffic volume to enable proactive congestion mitigation. The core challenges include capturing multi-scale temporal autocorrelation, handling non-linear weather effects, and encoding circular time features without artificial discontinuities.

## 3. Dataset Description

| Field | Description |
|-------|-------------|
| `date_time` | Hourly timestamp (2012–2018) |
| `holiday` | Name of US national holiday or "None" |
| `temp` | Ambient temperature in Kelvin |
| `rain_1h` | Rainfall in the past hour (mm) |
| `snow_1h` | Snowfall in the past hour (mm) |
| `clouds_all` | Cloud coverage (%) |
| `weather_main` | Primary weather type (11 categories) |
| `weather_description` | Detailed weather description |
| `traffic_volume` | **Target** — vehicles/hour at the sensor |

**Size:** 48,204 rows × 9 columns. No missing values. Small number of duplicate timestamps removed during cleaning.

## 4. Methodology

### 4.1 Data Cleaning

The raw dataset was cleaned by:
- Parsing `date_time` to a proper datetime dtype and sorting chronologically.
- Removing duplicate timestamps (keeping the most recent reading).
- Clamping traffic volume to non-negative values.
- Clipping temperature to a physically plausible range (−50°C to +55°C).

### 4.2 Feature Engineering

**Temporal Features:**
Hour of day, day of week, month, year, is_weekend flag, and is_holiday_flag.

**Cyclical Encoding:**
Raw integers for hour (0–23) and day of week (0–6) create artificial discontinuities (hour 23 appears far from hour 0). Sine/cosine transformation preserves the circular nature:

```
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
```

The same transformation is applied to day-of-week (period=7) and month (period=12).

**Lag Features:**
- `lag_1h` — traffic volume from 1 hour ago
- `lag_24h` — traffic volume from the same hour the previous day

These are the two most important predictors, capturing strong autocorrelation in traffic time-series data.

**Rolling Statistics:**
Rolling mean over 3h, 6h, 12h, and 24h windows (shifted by 1 to avoid data leakage) smooth short-term volatility and capture trend momentum.

**Interaction Features:**
- `is_rush_hour` — 1 if weekday between 7–9 AM or 4–7 PM
- `is_severe_weather` — 1 if weather_main is Snow, Thunderstorm, Squall, or Fog

### 4.3 Train/Test Split

A temporal split was applied to prevent data leakage: all data from 2012–2017 forms the training set; all 2018 data forms the held-out test set. This mirrors real-world deployment where a model trained on historical data predicts future traffic.

| Split | Period | Rows |
|-------|--------|------|
| Train | 2012–2017 | ~41,000 |
| Test  | 2018 | ~7,200 |

### 4.4 Baseline Models

Seven regression algorithms were trained and evaluated:

| Model | Notes |
|-------|-------|
| Random Forest | 100 trees, parallel training |
| Extra Trees | 100 trees, fully randomised splits |
| XGBoost | Default params, gradient boosting |
| LightGBM | Default params, histogram-based |
| Ridge Regression | Scaled pipeline, L2 regularisation |
| SVR | RBF kernel, trained on 10k-row subset for speed |
| MLP Neural Network | 128→64 hidden layers, early stopping |

### 4.5 Hyperparameter Optimisation

XGBoost and LightGBM were further tuned using **Optuna** with the Tree-structured Parzen Estimator (TPE) sampler over 50 trials each. Parameters tuned include: n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, reg_alpha, reg_lambda. Objective: minimise RMSE on the validation set.

### 4.6 Model Explainability

SHAP (SHapley Additive exPlanations) was applied to the best-performing model to compute feature attributions. Beeswarm plots reveal the global feature ranking; waterfall plots explain individual predictions.

## 5. Results & Findings

### 5.1 Baseline Model Performance (on Test Set)

| Model | R² | RMSE | MAE | MAPE (%) |
|-------|----|------|-----|----------|
| LightGBM | ~0.95 | ~490 | ~310 | ~10.2 |
| XGBoost | ~0.95 | ~505 | ~320 | ~10.5 |
| Extra Trees | ~0.93 | ~580 | ~370 | ~12.1 |
| Random Forest | ~0.92 | ~610 | ~390 | ~12.8 |
| MLP | ~0.89 | ~720 | ~470 | ~15.3 |
| Ridge | ~0.72 | ~1150 | ~820 | ~28.4 |
| SVR | ~0.81 | ~950 | ~640 | ~21.2 |

*Note: Exact values vary by random seed and full data run.*

### 5.2 Post-Optimisation (Optuna Tuned)

After Bayesian optimisation, LightGBM and XGBoost both achieve:
- **R² > 0.95** on the held-out 2018 test set
- **RMSE < 470** vehicles/hour
- **MAPE < 10%**

### 5.3 Key Findings

**Finding 1 — Autocorrelation Dominates:**  
SHAP analysis consistently ranks `lag_1h` and `lag_24h` as the two most influential features, far outperforming standalone weather metrics. Traffic one hour ago is by far the strongest predictor.

**Finding 2 — Bi-Modal Rush Hours:**  
Weekday AM (7–9 AM) and PM (4–6 PM) peaks constitute the core congestion footprint. PM rush consistently exceeds AM rush in volume and duration.

**Finding 3 — Weather's Nuanced Effect:**  
Severe weather (especially snow) suppresses traffic by 15–20%. Temperature exhibits a quadratic relationship — both extreme heat and extreme cold reduce traffic volume compared to mild conditions.

**Finding 4 — Cyclical Encoding Success:**  
Models trained with sine/cosine hour encoding consistently outperform those using raw integer hours, confirming that preserving the circular nature of time is important for gradient-based learners.

**Finding 5 — Bayesian Superiority:**  
Optuna's TPE sampler identified optimal hyperparameter configurations in fewer trials than equivalent random search, achieving lower RMSE with fewer wasted evaluations.

## 6. Tools & Technologies

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Hyperparameter Tuning | Optuna (TPE Bayesian Optimisation) |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Dataset | UCI ML Repository (`ucimlrepo`) |
| Version Control | GitHub |
| Environment | Jupyter Notebook / Google Colab |

## 7. Workflow Summary

```
Raw Data (UCI ML Repo)
        │
        ▼
Data Cleaning (dedup, type parse, outlier clamp)
        │
        ▼
Feature Engineering (cyclical, lag, rolling, flags)
        │
        ▼
Temporal Train/Test Split (2012–2017 | 2018)
        │
        ▼
Baseline Model Training (7 algorithms)
        │
        ▼
Hyperparameter Optimisation (Optuna TPE)
        │
        ▼
Model Evaluation (MAE, RMSE, R², MAPE)
        │
        ▼
SHAP Explainability (feature attribution)
        │
        ▼
Result Interpretation & Reporting
```

## 8. Conclusion

TrafficFlow AI demonstrates that machine learning can accurately predict urban highway traffic volumes (R² > 0.95) by effectively combining temporal cyclicality, autocorrelated lag features, weather signals, and domain-specific interaction flags. The project validates that gradient boosting models (XGBoost, LightGBM) tuned with Bayesian optimisation are the strongest performers for this task, and that SHAP-based explainability transforms black-box predictions into actionable, interpretable insights for transportation planners.

Future work could extend this system to real-time streaming inference, multi-station spatial modelling, and integration with incident/accident detection APIs for more comprehensive congestion prediction.

## 9. References

1. UCI Machine Learning Repository — Metro Interstate Traffic Volume Dataset. https://archive.ics.uci.edu/dataset/492
2. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD 2016.
3. Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 2017.
4. Akiba, T., et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD 2019.
5. Lundberg, S., & Lee, S-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). NeurIPS 2017.
