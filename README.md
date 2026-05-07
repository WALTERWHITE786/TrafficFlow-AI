<<<<<<< HEAD
# 🚦 TrafficFlow AI: Intelligent Traffic Congestion Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![SRM IST](https://img.shields.io/badge/SRM-IST-red.svg)](https://www.srmist.edu.in)

> **B.Tech CSE AIML | III AIML A | SRM Institute of Science and Technology | 2026**

---

## 📋 Project Title

**TrafficFlow AI: Intelligent Traffic Congestion Prediction Using Machine Learning**

---

## 📝 Abstract

Urban traffic congestion costs the global economy over $1 trillion annually in lost productivity and fuel waste. This project builds an end-to-end intelligent machine learning system to predict hourly traffic congestion levels on the I-94 interstate highway (Minneapolis–St. Paul, MN) using the Metro Interstate Traffic Volume dataset — 48,204 hourly observations from 2012–2018.

The system employs rigorous feature engineering (cyclical sine/cosine encoding, autocorrelated lag features, rolling statistical windows, and weather-traffic interaction flags), benchmarks 7 baseline ML algorithms, and applies Bayesian hyperparameter optimisation via Optuna TPE on the top-performing gradient boosting models (XGBoost and LightGBM). The final system achieves **R² > 0.95** on the held-out test set. SHAP explainability reveals that lag features (traffic from 1 hour and 24 hours ago) are the dominant predictors, far outweighing direct weather inputs. The project demonstrates that integrating temporal autocorrelation with meteorological conditions and calendar features produces highly accurate, interpretable traffic forecasting suitable for real-world intelligent transportation systems.

---

## ❓ Problem Statement

Given historical hourly traffic volume, weather conditions, and temporal metadata from the I-94 ATW MN DOT station, predict future traffic volume with sufficient accuracy to enable proactive congestion management. Challenges include multi-scale temporal autocorrelation, non-linear weather effects, circular time encoding, and efficient hyperparameter search across a large model space.

---

## 📊 Dataset Source

| Attribute | Detail |
|-----------|--------|
| **Name** | Metro Interstate Traffic Volume |
| **Source** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/492) (ID: 492) |
| **Location** | I-94 ATW MN DOT Station, Minneapolis–St. Paul, MN |
| **Period** | 2012–2018 (hourly) |
| **Observations** | 48,204 rows |
| **Features** | datetime, temperature, rain, snow, clouds, holiday, weather type |
| **Target** | `traffic_volume` — vehicles per hour |

---

## ⚙️ Methodology / Workflow

```
Raw Data (UCI ML Repo)
        │
        ▼
1. Data Understanding    → notebooks/data_understanding.ipynb
        │
        ▼
2. Data Cleaning         → src/preprocessing.py
   (dedup, type parse, outlier clamping)
        │
        ▼
3. Feature Engineering   → src/preprocessing.py
   (cyclical encoding, lag features, rolling stats, interaction flags)
        │
        ▼
4. EDA & Visualization   → notebooks/visualization.ipynb + src/analysis.py
   (hourly/weekly/seasonal profiles, weather impact, correlation)
        │
        ▼
5. Model Development     → src/model.py + TrafficFlow_AI.ipynb
   (7 baseline models → Optuna Bayesian tuning)
        │
        ▼
6. Evaluation            → MAE, RMSE, R², MAPE
        │
        ▼
7. SHAP Explainability   → Feature importance, beeswarm + waterfall plots
        │
        ▼
8. Result Interpretation → report/mini_project_report.md
```

---

## 🛠️ Tools Used

| Category | Libraries |
|----------|-----------|
| Language | Python 3.10+ |
| Data | `pandas`, `numpy` |
| ML Models | `scikit-learn`, `xgboost`, `lightgbm` |
| Hyperparameter Tuning | `optuna` (Bayesian TPE) |
| Explainability | `shap` |
| Visualisation | `matplotlib`, `seaborn`, `plotly` |
| Dataset | `ucimlrepo` |
| Notebooks | `jupyter` |

---

## 🏆 Results / Findings

| Finding | Detail |
|---------|--------|
| **Best Model** | LightGBM (Optuna-tuned) — R² > 0.95, MAPE < 10% |
| **Top Features** | `lag_1h`, `lag_24h` dominate all weather and calendar features (SHAP) |
| **Rush Hours** | Bi-modal weekday peaks at 7–9 AM and 4–6 PM |
| **Weather Effect** | Snow reduces volume by ~15–20%; temperature has a quadratic relationship |
| **Cyclical Encoding** | Sin/cos encoding of hour significantly outperforms raw integer encoding |
| **Bayesian Tuning** | Optuna TPE converges faster and achieves lower RMSE than random search |

---

## 📁 Repository Structure

```
MiniProject/
│
├── README.md                          ← This file
├── requirements.txt                   ← Python dependencies
│
├── docs/
│   ├── abstract.md                    ← Project abstract (150–200 words)
│   ├── problem_statement.md           ← Detailed problem statement
│   └── presentation.pptx              ← [To be added — project slides]
│
├── dataset/
│   ├── raw_data/                      ← Original UCI dataset CSV
│   └── processed_data/                ← Feature-engineered dataset CSV
│
├── notebooks/
│   ├── data_understanding.ipynb       ← Phase 1: Dataset profiling
│   ├── preprocessing.ipynb            ← Phase 2: Cleaning & feature engineering
│   └── visualization.ipynb            ← Phase 3: EDA visualisations
│
├── src/
│   ├── preprocessing.py               ← Data loading, cleaning, feature engineering
│   ├── analysis.py                    ← Statistical analysis & EDA functions
│   └── model.py                       ← Model training, tuning, evaluation, SHAP
│
├── outputs/
│   ├── graphs/                        ← All generated visualisation PNGs
│   └── results/                       ← Saved model files (.pkl) + metrics CSV
│
├── report/
│   └── mini_project_report.md         ← Full mini project report
│
└── TrafficFlow_AI.ipynb               ← Main consolidated notebook (full pipeline)
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/WALTERWHITE786/TrafficFlow-AI.git
cd TrafficFlow-AI
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the pipeline

**Option A — Run notebooks in order:**
```bash
jupyter notebook
# Open: notebooks/data_understanding.ipynb → preprocessing.ipynb → visualization.ipynb
```

**Option B — Run the full pipeline via src:**
```bash
python src/preprocessing.py   # Download, clean, engineer features
python src/analysis.py        # EDA & statistical summaries
python src/model.py           # Train, tune, evaluate, save model
```

**Option C — Main consolidated notebook:**
```bash
jupyter notebook TrafficFlow_AI.ipynb
```

---

## 👥 Team Members

| Name | Roll Number | Contribution |
|------|-------------|--------------|
| **Wasim Sharafath M Y** | RA2311026050171 | Feature engineering, model development, Optuna tuning, SHAP analysis |
| **Arun Prasath A K** | RA2311026050057 | Data understanding, EDA, visualisation, documentation |

---

## 📄 License

This project is submitted as part of the **Data Science Mini Project** for the B.Tech CSE (AI & ML) programme at SRM Institute of Science and Technology, 2026.
=======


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
>>>>>>> 5e5d4ebd006d865fd5fc6d77dc147658543e90a7
