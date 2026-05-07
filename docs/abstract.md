# TrafficFlow AI: Abstract

**Project Title:** TrafficFlow AI: Intelligent Traffic Congestion Prediction Using Machine Learning

**Institution:** SRM Institute of Science and Technology  
**Department:** B.Tech CSE (Artificial Intelligence & Machine Learning)  
**Batch:** III AIML A, 2026  
**Team Members:** Wasim Sharafath M Y (RA2311026050171) | Arun Prasath A K (RA2311026050057)

---

## Abstract

Urban traffic congestion is one of the most persistent challenges facing modern cities, costing the global economy over $1 trillion annually in lost productivity, excess fuel consumption, and environmental damage. This project, TrafficFlow AI, presents an end-to-end intelligent machine learning system designed to predict hourly traffic congestion levels on the I-94 interstate highway (Minneapolis to St. Paul, Minnesota) using the Metro Interstate Traffic Volume dataset from the UCI Machine Learning Repository, comprising 48,204 hourly observations spanning 2012 to 2018.

The system employs rigorous feature engineering, including cyclical sine/cosine encoding of temporal variables to preserve circular time patterns, autocorrelated lag features (1-hour and 24-hour), rolling statistical windows (3h, 6h, 12h, 24h), and composite weather-traffic interaction flags. Seven distinct machine learning algorithms are benchmarked as baselines — Random Forest, Extra Trees, XGBoost, LightGBM, Ridge Regression, SVR, and Deep Neural Networks — and the two best performers are further optimised using state-of-the-art Bayesian hyperparameter search via Optuna (Tree-structured Parzen Estimator). The final models achieve R² > 0.95, with lag features (traffic from 1 hour ago and the same hour the previous day) identified as the dominant predictors through SHAP (SHapley Additive exPlanations) analysis. The system demonstrates that integrating temporal autocorrelation with weather conditions and calendar-based features produces highly accurate and interpretable traffic forecasting suitable for real-time deployment in intelligent transportation systems.

**Keywords:** Traffic Congestion Prediction, Machine Learning, XGBoost, LightGBM, Optuna, SHAP, Feature Engineering, Time-Series Forecasting
