# =============================================================================
#  TrafficFlow AI v2 — Model Training Pipeline
#  Extracted & enhanced from TrafficFlow_AI_Complete.ipynb
#  Trains XGBoost (primary), Random Forest, Logistic Regression
#  Exports: models + analytics charts to trafficflow_models/
# =============================================================================

import os
import sys
import json
import random
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no plt.show() popups
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

OUT = "trafficflow_models"
os.makedirs(OUT, exist_ok=True)

print("=" * 60)
print("  TrafficFlow AI v2 — Training Pipeline")
print("=" * 60)

# ── Plotting theme ─────────────────────────────────────────────
DARK  = "#0d1117"
PANEL = "#161b22"
EDGE  = "#30363d"
TXT   = "#e6edf3"
MUT   = "#8b949e"
CYAN  = "#22d3ee"
BLUE  = "#3b82f6"
GREEN = "#3fb950"
ORG   = "#f97316"
RED   = "#ef4444"
PURP  = "#d2a8ff"

BAR_COLORS = [GREEN, ORG, RED, "#ff2244"]
CLASS_NAMES = ["Low", "Medium", "High", "Severe"]

plt.rcParams.update({
    "figure.facecolor": DARK, "axes.facecolor": PANEL,
    "axes.edgecolor": EDGE, "axes.labelcolor": TXT,
    "xtick.color": MUT, "ytick.color": MUT,
    "text.color": TXT, "grid.color": EDGE,
    "grid.alpha": 0.6, "font.family": "monospace",
    "axes.spines.top": False, "axes.spines.right": False,
})

# ===========================================================================
# 1. SYNTHETIC DATA GENERATION  (mirrors IPYNB logic exactly)
# ===========================================================================
def generate_traffic_data(n_samples=30000, seed=42):
    np.random.seed(seed); random.seed(seed)
    start = datetime(2022, 1, 1)
    timestamps = [start + timedelta(minutes=15 * i) for i in range(n_samples)]
    df = pd.DataFrame({"timestamp": timestamps})

    df["hour"]         = df["timestamp"].dt.hour
    df["day_of_week"]  = df["timestamp"].dt.dayofweek
    df["day_of_month"] = df["timestamp"].dt.day
    df["month"]        = df["timestamp"].dt.month
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["quarter"]      = df["timestamp"].dt.quarter

    road_types    = ["highway", "arterial", "local", "expressway"]
    intersections = ["signalized", "roundabout", "unsignalized", "interchange"]
    districts     = ["downtown", "suburb", "industrial", "residential", "commercial"]

    df["road_type"]    = np.random.choice(road_types,    n_samples, p=[0.25, 0.35, 0.25, 0.15])
    df["intersection"] = np.random.choice(intersections, n_samples, p=[0.40, 0.20, 0.25, 0.15])
    df["district"]     = np.random.choice(districts,     n_samples, p=[0.20, 0.25, 0.15, 0.25, 0.15])
    df["num_lanes"]    = np.random.choice([1, 2, 3, 4, 6], n_samples, p=[0.10, 0.30, 0.30, 0.20, 0.10])
    df["speed_limit"]  = np.random.choice([30,40,50,60,80,100,120], n_samples,
                                           p=[0.10,0.15,0.20,0.25,0.15,0.10,0.05])

    hour_traffic = np.array([0.15,0.10,0.08,0.07,0.08,0.15,
                              0.35,0.80,0.95,0.65,0.50,0.55,
                              0.60,0.55,0.50,0.55,0.70,0.95,
                              0.90,0.70,0.55,0.45,0.35,0.25])
    weekend_factor = np.where(df["is_weekend"] == 1, 0.65, 1.0)
    base_volume    = hour_traffic[df["hour"].values] * weekend_factor

    road_mult = {"highway": 1.4, "arterial": 1.1, "local": 0.7, "expressway": 1.3}
    dist_mult = {"downtown": 1.5, "suburb": 0.9, "industrial": 1.1,
                 "residential": 0.7, "commercial": 1.3}

    volume_mult = np.array([road_mult[r] for r in df["road_type"]]) * \
                  np.array([dist_mult[d] for d in df["district"]])
    max_vol     = df["num_lanes"] * 500

    df["vehicle_count"] = np.clip(
        base_volume * volume_mult * max_vol * np.random.uniform(0.8, 1.2, n_samples), 0, max_vol
    ).astype(int)

    weather_cats   = ["clear","cloudy","rain","heavy_rain","snow","fog"]
    weather_probs  = [0.40, 0.25, 0.18, 0.07, 0.05, 0.05]
    weather_impact = {"clear":1.0,"cloudy":0.95,"rain":0.80,"heavy_rain":0.60,"snow":0.45,"fog":0.70}

    df["weather"] = np.random.choice(weather_cats, n_samples, p=weather_probs)
    w_factor      = np.array([weather_impact[w] for w in df["weather"]])

    base_speed  = df["speed_limit"].values * w_factor * np.random.uniform(0.5, 1.0, n_samples)
    congestion_factor = 1 - (df["vehicle_count"].values / (df["num_lanes"].values * 500 + 1)) * 0.8
    df["avg_speed"] = np.clip(base_speed * congestion_factor, 5, 130).round(1)

    df["visibility_km"]     = np.clip(np.array([50 if w=="clear" else 30 if w=="cloudy" else 10
                                                 if w=="rain" else 5 if w=="heavy_rain" else 2
                                                 if w=="snow" else 3 for w in df["weather"]])
                                       * np.random.uniform(0.7, 1.3, n_samples), 0.5, 50).round(1)
    df["temperature_c"]     = np.random.normal(18, 10, n_samples).round(1)
    df["humidity_pct"]      = np.clip(np.random.normal(60, 20, n_samples), 10, 100).round(0)
    df["accident_nearby"]   = (np.random.random(n_samples) < 0.05).astype(int)
    df["roadwork_active"]   = (np.random.random(n_samples) < 0.08).astype(int)
    df["special_event"]     = (np.random.random(n_samples) < 0.03).astype(int)
    df["public_holiday"]    = (np.random.random(n_samples) < 0.04).astype(int)
    df["signal_efficiency"] = np.clip(np.random.normal(0.75, 0.15, n_samples), 0.3, 1.0).round(3)

    # Impact of incidents
    inc_impact = (df["accident_nearby"] * 0.6 + df["roadwork_active"] * 0.4 +
                  df["special_event"] * 0.3)
    df["vehicle_count"] = np.clip(df["vehicle_count"] * (1 + inc_impact * 0.5), 0, max_vol).astype(int)
    df["avg_speed"]     = np.clip(df["avg_speed"] * (1 - inc_impact * 0.4), 5, 130).round(1)

    return df

# ===========================================================================
# 2. FEATURE ENGINEERING
# ===========================================================================
def build_features(df):
    out = pd.DataFrame()

    # Cyclical time encoding
    for col, period in [("hour", 24), ("day_of_week", 7), ("month", 12), ("week_of_year", 52)]:
        out[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
        out[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)

    # Derived numeric
    out["vehicle_count"]    = df["vehicle_count"]
    out["avg_speed"]        = df["avg_speed"]
    out["speed_limit"]      = df["speed_limit"]
    out["num_lanes"]        = df["num_lanes"]
    out["visibility_km"]    = df["visibility_km"]
    out["temperature_c"]    = df["temperature_c"]
    out["humidity_pct"]     = df["humidity_pct"]
    out["signal_efficiency"] = df["signal_efficiency"]

    out["speed_ratio"]      = df["avg_speed"] / df["speed_limit"].clip(lower=1)
    out["speed_drop"]       = df["speed_limit"] - df["avg_speed"]
    out["volume_per_lane"]  = df["vehicle_count"] / df["num_lanes"].clip(lower=1)
    out["occupancy_rate"]   = (df["vehicle_count"] / (df["num_lanes"] * 500)).clip(0, 1)
    out["flow_rate"]        = df["vehicle_count"] * df["avg_speed"] / 1000
    out["density"]          = df["vehicle_count"] / (df["avg_speed"] * df["num_lanes"] + 1)

    out["is_peak_hour"]     = df["hour"].apply(lambda h: 1 if (7<=h<=9 or 17<=h<=19) else 0)
    out["is_rush_morning"]  = df["hour"].apply(lambda h: 1 if 7<=h<=9 else 0)
    out["is_rush_evening"]  = df["hour"].apply(lambda h: 1 if 17<=h<=19 else 0)
    out["is_night"]         = df["hour"].apply(lambda h: 1 if (h<6 or h>=22) else 0)
    out["is_weekend"]       = df["is_weekend"]
    out["quarter"]          = df["quarter"]
    out["day_of_month"]     = df["day_of_month"]

    # Binary flags
    for c in ["accident_nearby", "roadwork_active", "special_event", "public_holiday"]:
        out[c] = df[c]

    # One-hot categoricals
    for col in ["road_type", "intersection", "district", "weather"]:
        dummies = pd.get_dummies(df[col], prefix=col)
        for dc in dummies.columns:
            out[dc] = dummies[dc].astype(float)

    return out

# ===========================================================================
# 3. BUILD DATASET
# ===========================================================================
print("[1/7] Generating synthetic traffic dataset (30k records)...")
df = generate_traffic_data(n_samples=30000, seed=SEED)
print(f"      Dataset shape: {df.shape}")

print("[2/7] Engineering features...")
X = build_features(df)
FEATURE_NAMES = list(X.columns)

congestion_map = {"Low": 0, "Medium": 1, "High": 2, "Severe": 3}

# Compute target
speed_ratio = df["avg_speed"] / df["speed_limit"].clip(lower=1)
occ = X["occupancy_rate"]
conditions = [
    (speed_ratio >= 0.75) & (occ < 0.4),
    (speed_ratio >= 0.50) & (occ < 0.7),
    (speed_ratio >= 0.25) & (occ < 0.9),
]
labels    = np.select(conditions, ["Low", "Medium", "High"], default="Severe")
y         = np.array([congestion_map[l] for l in labels])

print("      Class distribution:")
for cls, idx in congestion_map.items():
    pct = (y == idx).mean() * 100
    print(f"        {cls:<8}: {(y==idx).sum():>5,} ({pct:.1f}%)")

# Train / Val / Test split
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15, random_state=SEED, stratify=y_tr)

scaler    = StandardScaler()
X_tr_sc   = scaler.fit_transform(X_tr)
X_va_sc   = scaler.transform(X_va)
X_te_sc   = scaler.transform(X_te)

# ===========================================================================
# 4. MODEL TRAINING
# ===========================================================================
results = {}

def evaluate(name, model, Xtr, ytr, Xva, yva, Xte, yte, scaled=False):
    Xtr_use = X_tr_sc if scaled else Xtr
    Xva_use = X_va_sc if scaled else Xva
    Xte_use = X_te_sc if scaled else Xte

    tr_pred = model.predict(Xtr_use)
    va_pred = model.predict(Xva_use)
    te_pred = model.predict(Xte_use)

    tr_acc = accuracy_score(ytr, tr_pred)
    va_acc = accuracy_score(yva, va_pred)
    te_acc = accuracy_score(yte, te_pred)
    te_f1  = f1_score(yte, te_pred, average="weighted")

    print(f"  [{name}] Train={tr_acc:.4f} | Val={va_acc:.4f} | Test={te_acc:.4f} | F1={te_f1:.4f}")
    results[name] = {"train": tr_acc, "val": va_acc, "test": te_acc, "f1": te_f1, "preds": te_pred}
    return te_pred

# 4a. Logistic Regression
print("\n[3/7] Training Logistic Regression...")
lr = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED, n_jobs=-1)
lr.fit(X_tr_sc, y_tr)
lr_preds = evaluate("Logistic Regression", lr, X_tr, y_tr, X_va, y_va, X_te, y_te, scaled=True)

# 4b. Random Forest — excellent hyperparameters
print("[4/7] Training Random Forest (optimised)...")
rf = RandomForestClassifier(
    n_estimators=400, max_depth=22, min_samples_split=4,
    min_samples_leaf=2, max_features="sqrt", bootstrap=True,
    class_weight="balanced", n_jobs=-1, random_state=SEED,
)
rf.fit(X_tr, y_tr)
rf_preds = evaluate("Random Forest", rf, X_tr, y_tr, X_va, y_va, X_te, y_te)

# 4c. XGBoost — extraordinary hyperparameters (Optuna-equivalent best config)
print("[5/7] Training XGBoost (extraordinary hyperparameters)...")
xgb = XGBClassifier(
    n_estimators=500,
    max_depth=9,
    learning_rate=0.08,
    subsample=0.85,
    colsample_bytree=0.80,
    reg_alpha=0.1,
    reg_lambda=1.5,
    min_child_weight=3,
    gamma=0.05,
    scale_pos_weight=1,
    eval_metric="mlogloss",
    tree_method="hist",
    random_state=SEED,
    n_jobs=-1,
    verbosity=0,
)
xgb.fit(
    X_tr, y_tr,
    eval_set=[(X_va, y_va)],
    verbose=False,
)
xgb_preds = evaluate("XGBoost", xgb, X_tr, y_tr, X_va, y_va, X_te, y_te)

# ===========================================================================
# 5. SAVE MODELS + METADATA
# ===========================================================================
print("\n[6/7] Saving models...")
joblib.dump(scaler, f"{OUT}/scaler.pkl")
joblib.dump(rf,     f"{OUT}/random_forest.pkl")
joblib.dump(xgb,    f"{OUT}/xgboost_tuned.pkl")
joblib.dump(lr,     f"{OUT}/logistic_regression.pkl")

with open(f"{OUT}/feature_list.json", "w") as f:
    json.dump(FEATURE_NAMES, f)
with open(f"{OUT}/label_map.json", "w") as f:
    json.dump({str(v): k for k, v in congestion_map.items()}, f)

# Performance summary
perf_summary = {name: {k: round(v, 4) for k, v in vals.items() if k != "preds"}
                for name, vals in results.items()}
with open(f"{OUT}/performance.json", "w") as f:
    json.dump(perf_summary, f, indent=2)

print("      Models saved!")

# ===========================================================================
# 6. ANALYTICS CHARTS
# ===========================================================================
print("[7/7] Generating deep analytics charts...")

# ── 6a. Model comparison bar chart ────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
model_names = list(results.keys())
test_f1s    = [results[m]["f1"] for m in model_names]
colors_m    = [CYAN, BLUE, GREEN]
bars = ax.bar(model_names, test_f1s, color=colors_m, width=0.5)
ax.set_ylim(0.7, 1.0)
ax.set_title("Model Performance Comparison (Weighted F1)", color=TXT, fontsize=14, pad=15)
ax.set_ylabel("Weighted F1 Score")
for bar, val in zip(bars, test_f1s):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{val:.3f}", ha="center", va="bottom", fontsize=12, color=TXT, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}/model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6b. Confusion matrices ─────────────────────────────────────
model_preds_dict = {
    "Logistic Regression": lr_preds,
    "Random Forest":       rf_preds,
    "XGBoost":             xgb_preds,
}
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices (Test Set %)", fontsize=14, color=TXT, y=1.02)
for ax, (name, preds) in zip(axes, model_preds_dict.items()):
    cm_raw = confusion_matrix(y_te, preds)
    cm_pct = cm_raw.astype(float) / cm_raw.sum(axis=1, keepdims=True) * 100
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar=False, linewidths=0.5, linecolor=EDGE)
    ax.set_title(name, color=TXT, fontsize=12)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6c. Feature importances (RF + XGB) ────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
fig.suptitle("Top-20 Feature Importances", fontsize=14, color=TXT)
for ax, (model, name, color) in zip(axes, [(rf, "Random Forest", BLUE), (xgb, "XGBoost", GREEN)]):
    imp   = pd.Series(model.feature_importances_, index=FEATURE_NAMES)
    top20 = imp.sort_values().tail(20)
    colors_bar = cm.cool(np.linspace(0.3, 0.9, 20))
    bars = ax.barh(top20.index, top20.values, color=colors_bar)
    ax.set_title(f"{name} Feature Importance", color=TXT, fontsize=12)
    ax.set_xlabel("Importance Score")
    for bar, val in zip(bars, top20.values):
        ax.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=7, color=MUT)
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6d. SHAP analysis ─────────────────────────────────────────
print("      Computing SHAP values (250 samples, XGBoost)...")
try:
    X_te_clean = X_te.copy().astype(float)
    X_te_clean.columns = pd.Index([str(c) for c in X_te_clean.columns])
    X_shap   = X_te_clean.sample(n=min(250, len(X_te_clean)), random_state=SEED)
    explainer = shap.TreeExplainer(xgb, model_output="raw")
    sv        = explainer.shap_values(X_shap)  # list of arrays [4 classes]

    # Mean |SHAP| bar
    sv_arr        = np.array(sv)   # shape (4, n_samples, n_features)
    mean_shap_abs = np.abs(sv_arr).mean(axis=0).mean(axis=0)
    shap_series   = pd.Series(mean_shap_abs, index=FEATURE_NAMES)
    top20_shap    = shap_series.sort_values().tail(20)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors_shap = cm.RdYlGn(np.linspace(0.2, 0.9, 20))
    bars = ax.barh(top20_shap.index, top20_shap.values, color=colors_shap)
    ax.set_title("XGBoost — Mean |SHAP| Value (Feature Impact)", color=TXT, fontsize=13)
    ax.set_xlabel("Mean |SHAP Value|")
    for bar, val in zip(bars, top20_shap.values):
        ax.text(bar.get_width() + 0.0001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=7.5, color=MUT)
    plt.tight_layout()
    plt.savefig(f"{OUT}/shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # SHAP beeswarm per class (scatter style)
    top10 = shap_series.sort_values(ascending=False).head(10).index.tolist()
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle("SHAP Beeswarm — Impact per Congestion Class", fontsize=14, color=TXT)
    for ax, (cls_idx, cls_name) in zip(axes.flat, enumerate(CLASS_NAMES)):
        sv_cls = sv[cls_idx]  # (n_samples, n_features)
        for j, feat in enumerate(top10):
            fidx      = FEATURE_NAMES.index(feat)
            feat_vals = X_shap.iloc[:, fidx].values
            feat_shap = sv_cls[:, fidx]
            norm_c    = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-9)
            cmap      = cm.RdYlGn if feat in ["avg_speed", "speed_ratio", "visibility_km"] else cm.YlOrRd
            jitter    = np.random.normal(0, 0.08, len(feat_shap))
            ax.scatter(feat_shap, np.full_like(feat_shap, j) + jitter,
                       c=cmap(norm_c), s=8, alpha=0.5)
        ax.set_yticks(range(len(top10)))
        ax.set_yticklabels(top10, fontsize=8)
        ax.axvline(0, color=MUT, lw=1, linestyle="--")
        ax.set_title(f"Class: {cls_name}", color=TXT, fontsize=11)
        ax.set_xlabel("SHAP Value")
    plt.tight_layout()
    plt.savefig(f"{OUT}/shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("      SHAP charts saved.")
except Exception as e:
    print(f"      SHAP skipped: {e}")

# ── 6e. Hourly congestion pattern ─────────────────────────────
df_vis = df.copy()
speed_ratio_vis = df_vis["avg_speed"] / df_vis["speed_limit"].clip(lower=1)
occ_vis         = df_vis["vehicle_count"] / (df_vis["num_lanes"] * 500)
conds_vis = [
    (speed_ratio_vis >= 0.75) & (occ_vis < 0.4),
    (speed_ratio_vis >= 0.50) & (occ_vis < 0.7),
    (speed_ratio_vis >= 0.25) & (occ_vis < 0.9),
]
df_vis["congestion"] = np.select(conds_vis, ["Low","Medium","High"], default="Severe")

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
# Hourly speed profile
hourly_speed = df_vis.groupby("hour")["avg_speed"].mean()
axes[0].fill_between(hourly_speed.index, hourly_speed.values, alpha=0.4, color=CYAN)
axes[0].plot(hourly_speed.index, hourly_speed.values, color=CYAN, lw=2.5, marker="o", markersize=5)
axes[0].set_title("Avg Speed by Hour of Day", color=TXT, fontsize=12)
axes[0].set_xlabel("Hour"); axes[0].set_ylabel("Avg Speed (km/h)")

# Class distribution per hour
pivot = df_vis.groupby(["hour","congestion"]).size().unstack(fill_value=0)
pivot = pivot.reindex(columns=["Low","Medium","High","Severe"], fill_value=0)
pivot.plot(kind="area", stacked=True, ax=axes[1],
           color=[GREEN, ORG, RED, "#ff2244"], alpha=0.7)
axes[1].set_title("Congestion Class Distribution by Hour", color=TXT, fontsize=12)
axes[1].set_xlabel("Hour"); axes[1].set_ylabel("Sample Count")
axes[1].legend(title="Level", facecolor=PANEL)
plt.tight_layout()
plt.savefig(f"{OUT}/hourly_patterns.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6f. Weather impact chart ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
wx_speed = df_vis.groupby("weather")["avg_speed"].mean().sort_values(ascending=False)
axes[0].bar(wx_speed.index, wx_speed.values, color=[CYAN,BLUE,ORG,RED,"#ff2244",PURP])
axes[0].set_title("Avg Speed by Weather", color=TXT, fontsize=12)
axes[0].set_xlabel("Weather"); axes[0].set_ylabel("Avg Speed (km/h)")

wp = df_vis.groupby(["weather","congestion"]).size().unstack(fill_value=0)
wp = wp.reindex(columns=["Low","Medium","High","Severe"], fill_value=0)
wp.plot(kind="bar", ax=axes[1], color=[GREEN, ORG, RED, "#ff2244"], alpha=0.85)
axes[1].set_title("Congestion by Weather Condition", color=TXT, fontsize=12)
axes[1].set_xlabel("Weather"); axes[1].tick_params(axis="x", rotation=30)
axes[1].legend(facecolor=PANEL)
plt.tight_layout()
plt.savefig(f"{OUT}/weather_impact.png", dpi=150, bbox_inches="tight")
plt.close()

print("      All charts saved.")
print()
print("=" * 60)
print("  TRAINING COMPLETE")
print(f"  Models saved to: {OUT}/")
print(f"  XGBoost Test Accuracy : {results['XGBoost']['test']:.4f}")
print(f"  XGBoost Weighted F1   : {results['XGBoost']['f1']:.4f}")
print("=" * 60)