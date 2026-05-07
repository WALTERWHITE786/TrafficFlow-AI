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
