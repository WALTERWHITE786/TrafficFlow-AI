# TrafficFlow AI: Problem Statement

**Project Title:** TrafficFlow AI: Intelligent Traffic Congestion Prediction Using Machine Learning

---

## 1. Background

Traffic congestion is a global urban epidemic. In the United States alone, drivers waste an average of 54 hours per year stuck in traffic, translating to billions of dollars in economic losses. Interstate highways like I-94 in Minnesota serve as critical arteries for commuters and freight, yet they experience recurring and often unpredictable congestion patterns driven by the interaction of temporal rhythms, weather events, and calendar anomalies.

Traditional traffic management systems rely on static signal timing and reactive interventions — measures that are insufficient in dynamic, high-volume traffic environments. The emergence of abundant sensor data and machine learning presents an opportunity to shift from reactive to predictive traffic management.

## 2. Problem Definition

**Core Problem:** Given historical hourly traffic volume, weather conditions, and temporal metadata from the I-94 ATW MN DOT monitoring station, can we accurately predict future traffic volume levels with sufficient precision to enable proactive congestion management?

**Specific Challenges Addressed:**
- Traffic volume exhibits complex, multi-scale temporal patterns (hourly, daily, weekly, seasonal).
- Weather conditions introduce non-linear, threshold-driven effects on traffic behaviour.
- Raw time features (hour = 23 and hour = 0) are artificially discontinuous — standard encodings fail.
- Autocorrelation in time-series data must be explicitly captured via lag and rolling features.
- Hyperparameter tuning across 7+ models requires efficient, intelligent search strategies.

## 3. Research Questions

1. Which machine learning algorithms best capture the complex temporal and meteorological patterns in traffic data?
2. How significantly do lag features (autocorrelation) outperform direct weather and time predictors?
3. Can Bayesian hyperparameter optimisation (Optuna) meaningfully exceed baseline grid/random search performance?
4. Which features have the highest causal impact on traffic volume, as measured by SHAP values?

## 4. Dataset

| Attribute | Detail |
|-----------|--------|
| Name | Metro Interstate Traffic Volume |
| Source | UCI Machine Learning Repository (ID: 492) |
| Location | I-94 ATW MN DOT station, Minneapolis–St. Paul, MN |
| Time Span | 2012–2018 (hourly) |
| Observations | 48,204 rows |
| Features | Date/time, temperature, rain (mm/h), snow (mm/h), cloud cover (%), holiday flag, weather description |
| Target | traffic_volume (vehicles per hour) |

## 5. Objectives

1. Build a complete data science pipeline: collection → cleaning → EDA → feature engineering → modelling → evaluation → explainability.
2. Engineer domain-specific features that capture temporal cyclicality, lag effects, and weather interactions.
3. Identify the best-performing model family through systematic multi-algorithm benchmarking.
4. Optimise the champion model using Bayesian hyperparameter search (Optuna TPE).
5. Provide interpretable predictions using SHAP explainability to support stakeholder trust.
6. Achieve R² > 0.90 on the held-out 2018 test set.

## 6. Scope & Limitations

- **In Scope:** Historical prediction on the I-94 corridor; offline batch model training.
- **Out of Scope:** Real-time streaming inference; incident/accident prediction; multi-corridor generalisation.
- **Limitations:** Dataset covers a single interstate; model performance may degrade in cities with fundamentally different traffic dynamics. Weather lag effects beyond 1 hour are not modelled.

## 7. Expected Outcomes

A fully documented, reproducible machine learning system that:
- Predicts hourly traffic volume with R² > 0.95 and MAPE < 10%.
- Identifies hour-of-day, lag_1h, and lag_24h as top-ranked features via SHAP.
- Demonstrates that Bayesian optimisation outperforms random search in convergence speed and final RMSE.
- Provides an actionable foundation for intelligent transportation systems and urban planning agencies.
