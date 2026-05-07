# =============================================================================
#  TrafficFlow AI v2 — FastAPI Backend
#  Serves: predictions, impact analysis, geospatial feed, live WebSocket stream
# =============================================================================

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import pandas as pd
import numpy as np
import joblib
import json
import os
import asyncio
import random
import math

# ---------------------------------------------------------------------------
app = FastAPI(title="TrafficFlow AI v2", description="Real-time traffic congestion predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "trafficflow_models"))
DATA_DIR  = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

# ---------------------------------------------------------------------------
class TrafficInput(BaseModel):
    vehicle_count:   int   = 480
    avg_speed:       float = 42.0
    speed_limit:     int   = 60
    num_lanes:       int   = 3
    hour:            int   = 8
    is_weekend:      int   = 0
    weather:         str   = "clear"
    road_type:       str   = "arterial"
    # Legacy compat fields (kept so frontend doesn't break)
    accident_nearby: int   = 0
    roadwork_active: int   = 0
    special_event:   int   = 0

# ---------------------------------------------------------------------------
class Predictor:
    LABELS = {0: "Low", 1: "Medium", 2: "High", 3: "Severe"}
    EMOJIS = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Severe": "🔴"}

    def __init__(self):
        # Try v2 model first, fallback to v1
        v2_path = os.path.join(MODEL_DIR, "xgboost_v2_tuned.pkl")
        v1_path = os.path.join(MODEL_DIR, "xgboost_tuned.pkl")
        if os.path.exists(v2_path):
            self.model = joblib.load(v2_path)
            feat_path  = os.path.join(MODEL_DIR, "v2_feature_list.json")
            self.version = "v2"
        else:
            self.model = joblib.load(v1_path)
            feat_path  = os.path.join(MODEL_DIR, "feature_list.json")
            self.version = "v1"
        with open(feat_path) as f:
            self.features = json.load(f)
        print(f"[OK] Model {self.version} loaded — {len(self.features)} features.")

    def _build_row(self, d: dict) -> pd.DataFrame:
        row = dict.fromkeys(self.features, 0.0)

        # Raw inputs
        spd = float(d.get("avg_speed",   40))
        lmt = max(float(d.get("speed_limit", 60)), 1)
        cnt = float(d.get("vehicle_count", 300))
        lan = max(float(d.get("num_lanes",   3)),   1)
        h   = int(d.get("hour", 8))

        for col, val in [
            ("vehicle_count",  cnt),
            ("avg_speed",      spd),
            ("speed_limit",    lmt),
            ("num_lanes",      lan),
            ("hour",           h),
            ("is_weekend",     float(d.get("is_weekend", 0))),
            ("is_peak",        1.0 if (7 <= h <= 9 or 17 <= h <= 19) else 0.0),
            ("has_incident",   float(d.get("accident_nearby", 0))),
        ]:
            if col in row:
                row[col] = val

        # Derived
        cap = lan * 750
        if "speed_ratio"      in row: row["speed_ratio"]      = spd / lmt
        if "volume_pressure"  in row: row["volume_pressure"]  = min(cnt / cap, 1.3)
        if "volume_per_lane"  in row: row["volume_per_lane"]  = cnt / lan
        if "hour_sin"         in row: row["hour_sin"]         = float(np.sin(2 * np.pi * h / 24))
        if "hour_cos"         in row: row["hour_cos"]         = float(np.cos(2 * np.pi * h / 24))
        if "dow_sin"          in row: row["dow_sin"]          = float(np.sin(2 * np.pi * d.get("day_of_week", 2) / 7))
        if "dow_cos"          in row: row["dow_cos"]          = float(np.cos(2 * np.pi * d.get("day_of_week", 2) / 7))

        # One-hots: road_type (note: column name is road_X not road_type_X)
        rt = d.get("road_type", "arterial")
        for t in ["arterial", "expressway", "highway", "local"]:
            k1, k2 = f"road_{t}", f"road_type_{t}"
            if k1 in row: row[k1] = 1.0 if rt == t else 0.0
            if k2 in row: row[k2] = 1.0 if rt == t else 0.0

        # One-hots: weather
        wraw = d.get("weather", "clear")
        wmapped = "rain" if wraw in ("heavy_rain", "snow") else wraw if wraw in ("rain","fog") else "clear"
        for wt in ["clear", "rain", "fog"]:
            k = f"weather_{wt}"
            if k in row: row[k] = 1.0 if wmapped == wt else 0.0

        df = pd.DataFrame([row], columns=self.features)
        return df.fillna(0.0).astype(float)

    def predict(self, d: dict) -> dict:
        X   = self._build_row(d)
        idx = int(self.model.predict(X)[0])
        prb = self.model.predict_proba(X)[0]
        lvl = self.LABELS[idx]
        return {
            "congestion_level": lvl,
            "severity_index":   idx,
            "icon":             self.EMOJIS[lvl],
            "confidence":       round(float(prb[idx]) * 100, 1),
            "probabilities": {
                self.LABELS[i]: round(float(p) * 100, 1) for i, p in enumerate(prb)
            },
        }

predictor: Predictor | None = None

@app.on_event("startup")
async def startup():
    global predictor
    try:
        predictor = Predictor()
    except Exception as e:
        print(f"[WARN] Models not loaded: {e}")

# ---------------------------------------------------------------------------
# REST ENDPOINTS
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "models_ready": predictor is not None,
            "version": getattr(predictor, "version", "none")}

@app.get("/performance")
async def performance():
    path = os.path.join(MODEL_DIR, "performance.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="Performance data not found")

@app.get("/forecast")
async def forecast():
    """Generate 24-hour congestion forecast using the live model."""
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not ready")

    hours = list(range(24))
    # London traffic shape: base + commuter peaks
    hour_vol = [120,80,60,50,80,200,600,900,820,550,500,520,
                550,500,520,620,780,950,820,580,380,280,200,150]
    hour_spd = [58,60,62,63,60,52,35,22,26,40,44,42,
                40,43,42,38,28,18,24,38,48,52,56,58]
    weather_by_hour = ["clear"]*24

    results = []
    for h in hours:
        d = {
            "vehicle_count": hour_vol[h],
            "avg_speed": float(hour_spd[h]),
            "speed_limit": 60, "num_lanes": 3, "hour": h,
            "is_weekend": 0, "weather": weather_by_hour[h],
            "road_type": "arterial", "accident_nearby": 0,
            "roadwork_active": 0, "special_event": 0,
        }
        pred = predictor.predict(d)
        results.append({
            "hour": h,
            "label": f"{h:02d}:00",
            "congestion": pred["congestion_level"],
            "severity": pred["severity_index"],
            "confidence": pred["confidence"],
            "vehicle_count": hour_vol[h],
            "avg_speed": hour_spd[h],
        })
    return results

@app.get("/drift-report")
async def drift_report():
    """Simulate a drift detection report comparing live stream to training baseline."""
    # Baseline distribution (from training data)
    baseline = {"mean_speed": 41.2, "mean_volume": 485.0, "severe_pct": 26.7, "low_pct": 5.4}
    # Live stream snapshot (simulated with slight drift)
    live = {
        "mean_speed":  round(baseline["mean_speed"]  + random.uniform(-8, 8), 1),
        "mean_volume": round(baseline["mean_volume"] + random.uniform(-80, 120), 0),
        "severe_pct":  round(baseline["severe_pct"]  + random.uniform(-5, 10), 1),
        "low_pct":     round(baseline["low_pct"]     + random.uniform(-2, 5), 1),
    }
    def psi(b, l):
        # Population Stability Index approx
        b_r = max(b / 100, 1e-6); l_r = max(l / 100, 1e-6)
        return round((l_r - b_r) * math.log(l_r / b_r) * 100, 3)

    drift_score = abs(live["mean_speed"] - baseline["mean_speed"]) / baseline["mean_speed"]
    status = "STABLE" if drift_score < 0.1 else "DRIFT DETECTED" if drift_score < 0.2 else "CRITICAL DRIFT"
    color  = "#22c55e" if status == "STABLE" else "#eab308" if "DETECTED" in status else "#ef4444"

    features = [
        {"name": "Mean Speed",   "baseline": baseline["mean_speed"],  "live": live["mean_speed"],  "psi": psi(baseline["mean_speed"], live["mean_speed"]),   "unit": "km/h"},
        {"name": "Mean Volume",  "baseline": baseline["mean_volume"], "live": live["mean_volume"], "psi": psi(baseline["mean_volume"], live["mean_volume"]), "unit": "veh"},
        {"name": "Severe %",     "baseline": baseline["severe_pct"],  "live": live["severe_pct"],  "psi": psi(baseline["severe_pct"], live["severe_pct"]),   "unit": "%"},
        {"name": "Low %",        "baseline": baseline["low_pct"],     "live": live["low_pct"],     "psi": psi(baseline["low_pct"], live["low_pct"]),         "unit": "%"},
    ]
    return {"status": status, "color": color, "drift_score": round(drift_score * 100, 1), "features": features, "timestamp": "live"}

@app.post("/predict")
async def predict(inp: TrafficInput):
    global predictor
    if predictor is None:
        try:
            predictor = Predictor()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Models not ready: {e}")
    return predictor.predict(inp.dict())

@app.post("/analyze_impact")
async def analyze_impact(inp: TrafficInput):
    d = inp.dict()
    h   = d["hour"]
    spd = d["avg_speed"]
    cnt = d["vehicle_count"]
    lmt = max(d["speed_limit"], 1)

    def peak_score(h):
        if 7 <= h <= 9 or 17 <= h <= 19: return 1.0
        if 10 <= h <= 16: return 0.5
        return 0.15

    impacts = [
        {"feature": "Vehicle Volume",  "impact": round(min((cnt / 3000) * 100, 100), 1)},
        {"feature": "Speed vs Limit",  "impact": round(max(0, (1 - spd / lmt) * 100), 1)},
        {"feature": "Peak Hour",       "impact": round(peak_score(h) * 80, 1)},
        {"feature": "Accident Nearby", "impact": round(d["accident_nearby"] * 90, 1)},
        {"feature": "Roadwork",        "impact": round(d["roadwork_active"] * 70, 1)},
        {"feature": "Special Event",   "impact": round(d["special_event"] * 60, 1)},
        {"feature": "Weather",         "impact": round({"clear":8,"cloudy":20,"rain":55,"heavy_rain":80,"snow":90,"fog":65}.get(d["weather"], 10), 1)},
        {"feature": "Lane Pressure",   "impact": round(min(cnt / max(d["num_lanes"] * 600, 1), 1) * 85, 1)},
    ]
    impacts.sort(key=lambda x: x["impact"], reverse=True)
    return {"impacts": impacts}

# ---------------------------------------------------------------------------
# GEOSPATIAL ENDPOINTS
# ---------------------------------------------------------------------------
@app.get("/network-topology")
async def get_network():
    path = os.path.join(DATA_DIR, "road_network.json")
    if os.path.exists(path):
        return FileResponse(path)
    return JSONResponse(status_code=404, content={"error": "Topology not found. Run data_pipeline.py first."})

@app.get("/live-traffic-map")
async def get_live_map():
    path = os.path.join(DATA_DIR, "road_network.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        segments = json.load(f)
    live = []
    for s in segments:
        limit = s.get("speed_limit", 50)
        # Simulate realistic organic variation with peak-hour awareness
        hour_factor = 0.6 if 7 <= (s["segment_id"] % 24) <= 9 else 1.0
        speed = random.uniform(5, limit * hour_factor)
        ratio = speed / limit
        lvl = "Low" if ratio > 0.7 else "Medium" if ratio > 0.5 else "High" if ratio > 0.3 else "Severe"
        live.append({
            "segment_id": s["segment_id"],
            "speed": round(speed, 1),
            "congestion": lvl
        })
    return live

# ---------------------------------------------------------------------------
# WEBSOCKET — Live traffic stream
# ---------------------------------------------------------------------------
@app.websocket("/ws/traffic")
async def ws_traffic(ws: WebSocket):
    await ws.accept()
    global predictor
    if predictor is None:
        await ws.send_json({"error": "Models not ready."})
        await ws.close()
        return

    veh   = 350.0
    spd   = 52.0
    trend = 1
    tick  = 8
    accident = 0
    accident_ttl = 0
    weather_pool = ["clear", "clear", "clear", "rain", "fog", "cloudy"]
    current_weather = "clear"

    try:
        while True:
            # Organic drift
            veh   = max(30, min(2800, veh + random.uniform(-80, 110) * trend))
            spd   = max(8,  min(115, spd + random.uniform(-5, 5)))
            if veh > 1800: trend = -1
            if veh < 300:  trend =  1
            if random.random() < 0.04: tick = (tick + 1) % 24
            if random.random() < 0.02: current_weather = random.choice(weather_pool)

            # Incident injection
            if accident_ttl <= 0 and random.random() < 0.04:
                accident = 1
                accident_ttl = random.randint(8, 20)
                veh = min(2800, veh * 1.3)
                spd = max(8, spd * 0.5)
            elif accident_ttl > 0:
                accident_ttl -= 1
            else:
                accident = 0

            raw = {
                "hour": tick, "is_weekend": 0,
                "vehicle_count": int(veh), "avg_speed": round(spd, 1),
                "speed_limit": 60, "num_lanes": 3,
                "weather": current_weather, "road_type": "arterial",
                "accident_nearby": accident, "roadwork_active": 0, "special_event": 0,
            }
            pred = predictor.predict(raw)
            await ws.send_json({"live_metrics": raw, "prediction": pred,
                                "incident_active": bool(accident)})
            await asyncio.sleep(1.5)

    except WebSocketDisconnect:
        print("[WS] Client disconnected.")

# ---------------------------------------------------------------------------
# STATIC SERVING
# ---------------------------------------------------------------------------
_models_dir    = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "trafficflow_models"))
_frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))

if os.path.isdir(_models_dir):
    app.mount("/models", StaticFiles(directory=_models_dir), name="models")

if os.path.isdir(os.path.join(_frontend_dist, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(_frontend_dist, "assets")), name="assets")

@app.get("/{full_path:path}")
async def spa(full_path: str):
    fp = os.path.join(_frontend_dist, full_path)
    if os.path.isfile(fp):
        return FileResponse(fp)
    return FileResponse(os.path.join(_frontend_dist, "index.html"))
