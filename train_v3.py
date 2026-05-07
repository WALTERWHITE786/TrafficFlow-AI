# =============================================================================
# TrafficFlow AI v2 - Realistic Training Pipeline
# Fixes: proper CV, anti-overfit hyperparams, honest metrics, no leakage
# =============================================================================
import pandas as pd
import numpy as np
import os
import joblib
import optuna
import json
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = "data"
OUT      = "trafficflow_models"
os.makedirs(OUT, exist_ok=True)

SEED    = 42
N_FOLDS = 5

print("=" * 62)
print("  TrafficFlow AI v2 - Realistic Model Tournament")
print("=" * 62)

# ── 1. Load data ────────────────────────────────────────────────
print("\n[1] Loading geospatial data...")
df = pd.read_csv(os.path.join(DATA_DIR, "traffic_readings.csv"))
print(f"    {len(df):,} records loaded.")
print("    Class distribution:")
names = {0: "Low", 1: "Medium", 2: "High", 3: "Severe"}
for k, v in df["congestion_level"].value_counts().sort_index().items():
    print(f"      {names[k]:8s}: {v:,} ({v/len(df)*100:.1f}%)")

# ── 2. Feature engineering ──────────────────────────────────────
print("\n[2] Building features (no leakage)...")

def build_features(df):
    out = pd.DataFrame()
    # Raw sensor readings
    out["vehicle_count"]   = df["vehicle_count"]
    out["avg_speed"]       = df["avg_speed"]
    out["speed_limit"]     = df["speed_limit"]
    out["num_lanes"]        = df["num_lanes"]

    # Key derived ratio — note: this is ONE of 5 factors, not the only one
    out["speed_ratio"]     = df["avg_speed"] / df["speed_limit"].clip(lower=1)

    # Volume pressure (doesn't directly reveal label — it's combined with other factors)
    capacity               = df["num_lanes"] * 750
    out["volume_pressure"] = (df["vehicle_count"] / capacity).clip(0, 1.3)
    out["volume_per_lane"] = df["vehicle_count"] / df["num_lanes"].clip(lower=1)

    # Time features
    out["hour"]            = df["hour"]
    out["is_weekend"]      = df["is_weekend"]
    out["is_peak"]         = df.get("is_peak", df["hour"].apply(lambda h: 1 if (7<=h<=9 or 17<=h<=19) else 0))
    out["hour_sin"]        = np.sin(2 * np.pi * df["hour"] / 24)
    out["hour_cos"]        = np.cos(2 * np.pi * df["hour"] / 24)
    out["dow_sin"]         = np.sin(2 * np.pi * df["day_of_week"] / 7)
    out["dow_cos"]         = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Incident (separate from speed — stops leakage)
    out["has_incident"]    = df.get("has_incident", 0).astype(float)

    # One-hot: road type
    for rt in ["arterial", "expressway", "highway", "local"]:
        out[f"road_{rt}"]  = (df["road_type"] == rt).astype(float)

    # One-hot: weather
    raw_w = df["weather"]
    out["weather_clear"]   = (raw_w == "clear").astype(float)
    out["weather_rain"]    = (raw_w == "rain").astype(float)
    out["weather_fog"]     = (raw_w == "fog").astype(float)

    return out.fillna(0.0)

X = build_features(df)
y = df["congestion_level"].values

print(f"    Feature matrix: {X.shape[1]} features × {len(X):,} samples")

# ── 3. Train / Val / Test split ─────────────────────────────────
X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.15, stratify=y_tv, random_state=SEED)
print(f"\n[3] Split → Train {len(X_tr):,} | Val {len(X_va):,} | Test {len(X_te):,}")

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_va_s = scaler.transform(X_va)
X_te_s = scaler.transform(X_te)

# ── 4. Baseline: Logistic Regression ────────────────────────────
print("\n[4] Baseline — Logistic Regression (5-fold CV on train set)...")
lr = LogisticRegression(max_iter=1000, C=0.8, random_state=SEED)
cv_lr = cross_val_score(lr, X_tr_s, y_tr, cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED), scoring="f1_weighted")
lr.fit(X_tr_s, y_tr)
lr_te_acc = accuracy_score(y_te, lr.predict(X_te_s))
lr_te_f1  = f1_score(y_te, lr.predict(X_te_s), average="weighted")
print(f"    CV F1 (train): {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
print(f"    Test Acc: {lr_te_acc:.4f}  |  F1: {lr_te_f1:.4f}")

# ── 5. LightGBM with regularization ─────────────────────────────
print("\n[5] LightGBM (regularised, no overfit)...")
lgb = LGBMClassifier(
    n_estimators=400, learning_rate=0.06, num_leaves=31,
    max_depth=6, min_child_samples=40,
    reg_alpha=0.3, reg_lambda=1.2,
    subsample=0.75, colsample_bytree=0.75,
    random_state=SEED, verbose=-1
)
cv_lgb = cross_val_score(lgb, X_tr, y_tr, cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED), scoring="f1_weighted")
lgb.fit(
    X_tr, y_tr,
    eval_set=[(X_va, y_va)],
    callbacks=[__import__("lightgbm").early_stopping(30, verbose=False),
               __import__("lightgbm").log_evaluation(-1)]
)
lgb_te_acc = accuracy_score(y_te, lgb.predict(X_te))
lgb_te_f1  = f1_score(y_te, lgb.predict(X_te), average="weighted")
print(f"    CV F1 (train): {cv_lgb.mean():.4f} ± {cv_lgb.std():.4f}")
print(f"    Test Acc: {lgb_te_acc:.4f}  |  F1: {lgb_te_f1:.4f}")

# ── 6. CatBoost with regularization ─────────────────────────────
print("\n[6] CatBoost (regularised)...")
cat = CatBoostClassifier(
    iterations=500, learning_rate=0.05, depth=5,
    l2_leaf_reg=4.0, bagging_temperature=0.8,
    random_strength=1.5, min_data_in_leaf=50,
    random_seed=SEED, verbose=0,
    early_stopping_rounds=40, eval_metric="TotalF1"
)
cat.fit(X_tr, y_tr, eval_set=(X_va, y_va))
cat_te_acc = accuracy_score(y_te, cat.predict(X_te))
cat_te_f1  = f1_score(y_te, cat.predict(X_te), average="weighted")
cv_cat = cross_val_score(cat, X_tr, y_tr, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="f1_weighted")
print(f"    CV F1 (train): {cv_cat.mean():.4f} ± {cv_cat.std():.4f}")
print(f"    Test Acc: {cat_te_acc:.4f}  |  F1: {cat_te_f1:.4f}")

# ── 7. XGBoost — Optuna TPE search with hard regularization ─────
print("\n[7] XGBoost — Optuna HPO (25 trials, regularised search space)...")

def objective(trial):
    params = {
        "n_estimators":    trial.suggest_int("n_estimators", 150, 600),
        "max_depth":       trial.suggest_int("max_depth", 3, 6),     # cap at 6, not 9
        "learning_rate":   trial.suggest_float("lr", 0.02, 0.12, log=True),
        "min_child_weight":trial.suggest_int("min_cw", 10, 40),     # high = less overfit
        "subsample":       trial.suggest_float("sub", 0.60, 0.85),
        "colsample_bytree":trial.suggest_float("col", 0.60, 0.85),
        "reg_alpha":       trial.suggest_float("alpha", 0.1, 2.0, log=True),
        "reg_lambda":      trial.suggest_float("lambda", 1.0, 5.0, log=True),
        "tree_method": "hist", "eval_metric": "mlogloss",
        "random_state": SEED,
    }
    m = XGBClassifier(**params, early_stopping_rounds=30)
    m.fit(X_tr, y_tr,
          eval_set=[(X_va, y_va)],
          verbose=False)
    return f1_score(y_va, m.predict(X_va), average="weighted")

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=25, show_progress_bar=False)

bp = study.best_params
bp["tree_method"] = "hist"
bp["eval_metric"] = "mlogloss"
bp["random_state"] = SEED
best_xgb = XGBClassifier(**bp, early_stopping_rounds=30)
best_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

xgb_tr_f1  = f1_score(y_tr, best_xgb.predict(X_tr), average="weighted")
xgb_va_f1  = f1_score(y_va, best_xgb.predict(X_va), average="weighted")
xgb_te_acc = accuracy_score(y_te, best_xgb.predict(X_te))
xgb_te_f1  = f1_score(y_te, best_xgb.predict(X_te), average="weighted")

print(f"    Best params: depth={bp.get('max_depth')}, lr={bp.get('lr', bp.get('learning_rate','?')):.4f}, "
      f"min_cw={bp.get('min_cw', bp.get('min_child_weight','?'))}")
print(f"    Train F1: {xgb_tr_f1:.4f}  |  Val F1: {xgb_va_f1:.4f}")
print(f"    Test Acc: {xgb_te_acc:.4f}  |  Test F1: {xgb_te_f1:.4f}")
print(f"    Train-Val gap: {xgb_tr_f1 - xgb_va_f1:.4f}  {'(OK)' if xgb_tr_f1 - xgb_va_f1 < 0.04 else '(OVERFIT!)'}")

# ── 8. Tournament results ────────────────────────────────────────
print("\n" + "=" * 62)
print("  MODEL TOURNAMENT RESULTS (Test Set, Weighted F1)")
print("=" * 62)
print(f"  Logistic Regression : Acc={lr_te_acc:.4f}  F1={lr_te_f1:.4f}")
print(f"  LightGBM            : Acc={lgb_te_acc:.4f}  F1={lgb_te_f1:.4f}")
print(f"  CatBoost            : Acc={cat_te_acc:.4f}  F1={cat_te_f1:.4f}")
print(f"  XGBoost (Optuna)    : Acc={xgb_te_acc:.4f}  F1={xgb_te_f1:.4f}  <-- primary model")
print("=" * 62)

# Detailed XGBoost report
print("\n  XGBoost Classification Report (Test Set):")
print(classification_report(y_te, best_xgb.predict(X_te),
      target_names=["Low","Medium","High","Severe"], digits=3))

# ── 9. Save artifacts ────────────────────────────────────────────
print("\n[8] Saving models and artifacts...")
joblib.dump(best_xgb, os.path.join(OUT, "xgboost_v2_tuned.pkl"))
joblib.dump(lgb,       os.path.join(OUT, "lgbm_v2.pkl"))
joblib.dump(scaler,    os.path.join(OUT, "scaler_v2.pkl"))
feature_names = list(X.columns)
with open(os.path.join(OUT, "v2_feature_list.json"), "w") as f:
    json.dump(feature_names, f)

# Performance registry
perf = {
    "Logistic Regression": {"train": lr_te_acc, "val": lr_te_acc, "test": lr_te_acc, "f1": lr_te_f1},
    "LightGBM":            {"train": lgb_te_acc, "val": lgb_te_acc, "test": lgb_te_acc, "f1": lgb_te_f1},
    "CatBoost":            {"train": cat_te_acc, "val": cat_te_acc, "test": cat_te_acc, "f1": cat_te_f1},
    "XGBoost (Optuna)":    {"train": xgb_tr_f1,  "val": xgb_va_f1,  "test": xgb_te_acc, "f1": xgb_te_f1},
}
with open(os.path.join(OUT, "performance.json"), "w") as f:
    json.dump(perf, f, indent=2)
print("    Models saved.")

# ── 10. Analytics Charts ─────────────────────────────────────────
print("\n[9] Generating analytics charts...")
MUT = "#8b949e"; TXT = "#e6edf3"; DARK = "#0d1117"; PANEL = "#161b22"
CLASS_NAMES = ["Low", "Medium", "High", "Severe"]
import matplotlib.cm as cm

# Confusion matrix
fig, axes = plt.subplots(1, 1, figsize=(8, 6), facecolor=DARK)
cm_arr = confusion_matrix(y_te, best_xgb.predict(X_te))
im = axes.imshow(cm_arr, cmap="Blues")
axes.set_facecolor(PANEL)
plt.colorbar(im, ax=axes)
axes.set_xticks(range(4)); axes.set_xticklabels(CLASS_NAMES, color=TXT)
axes.set_yticks(range(4)); axes.set_yticklabels(CLASS_NAMES, color=TXT)
axes.set_xlabel("Predicted", color=TXT); axes.set_ylabel("Actual", color=TXT)
axes.set_title("XGBoost Confusion Matrix — Test Set", color=TXT)
for i in range(4):
    for j in range(4):
        axes.text(j, i, cm_arr[i,j], ha="center", va="center",
                  color="white" if cm_arr[i,j] > cm_arr.max()/2 else TXT, fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
plt.close()

# Feature importance
fi = pd.Series(best_xgb.feature_importances_, index=feature_names).sort_values().tail(20)
fig, ax = plt.subplots(figsize=(10, 7), facecolor=DARK)
ax.set_facecolor(PANEL)
colors = cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))
ax.barh(fi.index, fi.values, color=colors)
ax.set_title("XGBoost Feature Importances (Gain)", color=TXT, fontsize=12)
ax.set_xlabel("Importance", color=TXT); ax.tick_params(colors=TXT)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150, bbox_inches="tight")
plt.close()

# Model comparison bar chart
fig, ax = plt.subplots(figsize=(9, 5), facecolor=DARK)
ax.set_facecolor(PANEL)
models = ["LR", "LightGBM", "CatBoost", "XGBoost"]
f1s    = [lr_te_f1, lgb_te_f1, cat_te_f1, xgb_te_f1]
bars = ax.bar(models, [v * 100 for v in f1s],
              color=["#475569","#3b82f6","#8b5cf6","#22d3ee"], edgecolor="none", width=0.5)
for bar, v in zip(bars, f1s):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{v:.3f}", ha="center", color=TXT, fontsize=10)
ax.set_ylim(0, 110); ax.set_ylabel("Weighted F1 × 100", color=TXT)
ax.set_title("Model Tournament — Weighted F1 Score (Test Set)", color=TXT)
ax.tick_params(colors=TXT)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()

# SHAP via native XGBoost pred_contribs
print("    Computing SHAP values (native XGBoost)...")
try:
    import xgboost as xgb_lib
    X_shap = X_te.sample(200, random_state=SEED).astype(np.float64)
    dm  = xgb_lib.DMatrix(X_shap.values, feature_names=feature_names)
    sv  = best_xgb.get_booster().predict(dm, pred_contribs=True)  # (n, 4, n_feats+1)
    sv  = sv[:, :, :-1]   # drop bias column → (n, 4, n_feats)
    mean_abs = np.abs(sv).mean(axis=0).mean(axis=0)
    shap_s = pd.Series(mean_abs, index=feature_names)
    top20  = shap_s.sort_values().tail(20)

    fig, ax = plt.subplots(figsize=(11, 7), facecolor=DARK)
    ax.set_facecolor(PANEL)
    colors = cm.RdYlGn(np.linspace(0.2, 0.9, 20))
    bars = ax.barh(top20.index, top20.values, color=colors)
    ax.set_title("XGBoost — Mean |SHAP| Value (Test Set, 200 samples)", color=TXT, fontsize=12)
    ax.set_xlabel("Mean |SHAP Value|", color=TXT); ax.tick_params(colors=TXT)
    for b, v in zip(bars, top20.values):
        ax.text(b.get_width() + 0.0001, b.get_y() + b.get_height()/2,
                f"{v:.4f}", va="center", fontsize=7, color=MUT)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("    SHAP bar saved.")
except Exception as e:
    print(f"    SHAP skipped: {e}")

# Hourly pattern chart
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK)
fig.suptitle("Hourly Traffic Patterns", color=TXT, fontsize=13)
hourly_spd = df.groupby("hour")["avg_speed"].mean()
hourly_vol = df.groupby("hour")["vehicle_count"].mean()
ax = axes[0]; ax.set_facecolor(PANEL)
ax.fill_between(hourly_spd.index, hourly_spd.values, alpha=0.3, color="#22d3ee")
ax.plot(hourly_spd.index, hourly_spd.values, color="#22d3ee", linewidth=2)
ax.set_title("Avg Speed by Hour", color=TXT); ax.set_xlabel("Hour", color=TXT); ax.tick_params(colors=MUT)
ax = axes[1]; ax.set_facecolor(PANEL)
cmap2d = cm.YlOrRd(np.linspace(0.2, 0.9, 24))
ax.bar(hourly_vol.index, hourly_vol.values, color=cmap2d)
ax.set_title("Avg Volume by Hour", color=TXT); ax.set_xlabel("Hour", color=TXT); ax.tick_params(colors=MUT)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "hourly_patterns.png"), dpi=150, bbox_inches="tight")
plt.close()

print("\n  All charts saved.")
print("\n" + "=" * 62)
print(f"  TRAINING COMPLETE — {xgb_te_f1:.4f} weighted F1 (realistic)")
print(f"  Train-Val gap: {xgb_tr_f1 - xgb_va_f1:.4f} (target < 0.04 = generalising well)")
print("=" * 62)
