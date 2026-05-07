import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, CartesianGrid, Cell, RadarChart, Radar,
  PolarGrid, PolarAngleAxis, PolarRadiusAxis, AreaChart, Area,
  ComposedChart, ReferenceLine,
} from 'recharts';
import { Activity, Map, Cpu, BarChart2, Settings2, Zap, Radio, TrendingUp, AlertTriangle, Shield } from 'lucide-react';
import GeospatialMap from './GeospatialMap';
import './index.css';

const API = '';
const WS  = `ws://${window.location.host}/ws/traffic`;

const C = {
  Low:    '#22c55e',
  Medium: '#eab308',
  High:   '#f97316',
  Severe: '#ef4444',
};

const SEV_GRAD = ['#22c55e','#22c55e','#eab308','#f97316','#ef4444'];

const DEFAULT_FORM = {
  vehicle_count: 480, avg_speed: 42, speed_limit: 60,
  num_lanes: 3, hour: 8, is_weekend: 0,
  weather: 'clear', road_type: 'arterial',
  accident_nearby: 0, roadwork_active: 0, special_event: 0,
};

// ─────────────────────────────────────────────────────────────
// Sub-components
// ─────────────────────────────────────────────────────────────
function Gauge({ value, max = 3, label, color }) {
  const pct = Math.min(value / max, 1);
  const r = 36, cx = 44, cy = 44;
  const circ = 2 * Math.PI * r;
  return (
    <div style={{ textAlign: 'center' }}>
      <svg width={88} height={88} viewBox="0 0 88 88">
        <circle cx={cx} cy={cy} r={r} fill="none" stroke="#1e2a3a" strokeWidth={10} />
        <circle cx={cx} cy={cy} r={r} fill="none" stroke={color}
          strokeWidth={10} strokeDasharray={circ}
          strokeDashoffset={circ * (1 - pct)} strokeLinecap="round"
          style={{ transformOrigin: 'center', transform: 'rotate(-90deg)', transition: 'stroke-dashoffset 0.6s ease' }} />
        <text x={cx} y={cy + 5} textAnchor="middle" fill={color} fontSize={13} fontWeight="bold" fontFamily="Share Tech Mono">{value}</text>
      </svg>
      <div style={{ fontSize: 9, color: '#8b949e', letterSpacing: 1, marginTop: -4 }}>{label}</div>
    </div>
  );
}

function ProbBars({ probs }) {
  return (
    <div>
      {['Low','Medium','High','Severe'].map(lvl => (
        <div key={lvl} style={{ marginBottom: 7 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 3, color: '#94a3b8' }}>
            <span style={{ color: C[lvl] }}>{lvl}</span>
            <span>{probs?.[lvl] ?? 0}%</span>
          </div>
          <div style={{ height: 5, background: '#1e2a3a', borderRadius: 3, overflow: 'hidden' }}>
            <div style={{ height: '100%', width: `${probs?.[lvl] ?? 0}%`, background: C[lvl], borderRadius: 3, transition: 'width 0.5s ease' }} />
          </div>
        </div>
      ))}
    </div>
  );
}

function AnalyticsImage({ src, alt, onZoom }) {
  const [ok, setOk] = useState(true);
  return ok ? (
    <img className="chart-img" src={src} alt={alt} onError={() => setOk(false)} onClick={() => onZoom(src)} />
  ) : (
    <div className="img-missing">
      <span style={{ fontSize: 28 }}>📊</span>
      <span style={{ fontSize: 11, color: '#555', marginTop: 6 }}>Run train.py to generate</span>
    </div>
  );
}

function StatCard({ label, value, unit, color = '#00f0ff' }) {
  return (
    <div className="stat-card">
      <div style={{ fontSize: 9, color: '#8b949e', letterSpacing: 1.5 }}>{label}</div>
      <div style={{ marginTop: 5, fontSize: 20, fontWeight: 700, color, fontFamily: 'Share Tech Mono' }}>
        {value}<span style={{ fontSize: 10, color: '#8b949e', marginLeft: 3 }}>{unit}</span>
      </div>
    </div>
  );
}

const FORECAST_CMAP = (sev) => [C.Low, C.Low, C.Medium, C.High, C.Severe][sev] || C.Low;

function ForecastChart({ data }) {
  if (!data?.length) return <div className="waiting"><span>Loading forecast...</span></div>;
  return (
    <ResponsiveContainer width="100%" height={150}>
      <ComposedChart data={data} margin={{ top: 5, right: 10, left: -30, bottom: 0 }}>
        <defs>
          <linearGradient id="sevGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor="#ef4444" stopOpacity={0.4} />
            <stop offset="95%" stopColor="#ef4444" stopOpacity={0.05} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#1a2a40" />
        <XAxis dataKey="label" stroke="#475569" fontSize={8} interval={3} tick={{ fontFamily: 'Share Tech Mono' }} />
        <YAxis domain={[0, 3.5]} stroke="#475569" fontSize={9} ticks={[0,1,2,3]} tickFormatter={v => ['L','M','H','S'][v] || ''} />
        <Tooltip
          contentStyle={{ background: 'rgba(10,15,30,0.95)', border: '1px solid #22d3ee', fontSize: 11, borderRadius: 6 }}
          formatter={(v, n) => n === 'severity' ? [['Low','Medium','High','Severe'][Math.round(v)], 'Forecast'] : [`${v} veh`, 'Volume']}
        />
        <ReferenceLine y={2} stroke="#f97316" strokeDasharray="4 2" strokeWidth={1} />
        <Area type="monotone" dataKey="severity" fill="url(#sevGrad)" stroke="none" />
        <Line type="monotone" dataKey="severity" stroke="#22d3ee" strokeWidth={2.5}
          dot={d => (
            <circle key={d.index} cx={d.cx} cy={d.cy} r={4} fill={FORECAST_CMAP(Math.round(d.payload.severity))} stroke="none" />
          )}
          activeDot={{ r: 6 }} animationDuration={600} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

function DriftPanel({ data }) {
  if (!data) return <div className="img-missing"><span>Loading drift report...</span></div>;
  const statusColor = data.color || '#22c55e';
  return (
    <div style={{ padding: '0 16px 16px' }}>
      {/* Status badge */}
      <div style={{
        display: 'inline-flex', alignItems: 'center', gap: 10,
        padding: '8px 16px', borderRadius: 8, marginBottom: 16,
        border: `1px solid ${statusColor}44`,
        background: `${statusColor}11`,
        boxShadow: `0 0 16px ${statusColor}22`,
      }}>
        <Shield size={14} style={{ color: statusColor }} />
        <span style={{ color: statusColor, fontFamily: 'Share Tech Mono', fontSize: 12, letterSpacing: 2 }}>{data.status}</span>
        <span style={{ color: '#8b949e', fontSize: 10 }}>— PSI Score: {data.drift_score}%</span>
      </div>

      {/* Feature comparison table */}
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
        <thead>
          <tr>
            {['Feature', 'Baseline', 'Live', 'Δ Delta', 'PSI'].map(h => (
              <th key={h} style={{ padding: '6px 8px', borderBottom: '1px solid #1e2a3a', color: '#8b949e', fontSize: 9, letterSpacing: 1.5, textAlign: 'left', fontWeight: 400 }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.features?.map(f => {
            const delta = (f.live - f.baseline).toFixed(1);
            const driftColor = Math.abs(f.live - f.baseline) / f.baseline > 0.15 ? '#f97316' : '#22c55e';
            return (
              <tr key={f.name}>
                <td style={{ padding: '7px 8px', color: '#e6edf3', borderBottom: '1px solid #0d1521' }}>{f.name}</td>
                <td style={{ padding: '7px 8px', color: '#8b949e', borderBottom: '1px solid #0d1521' }}>{f.baseline} {f.unit}</td>
                <td style={{ padding: '7px 8px', color: '#e6edf3', borderBottom: '1px solid #0d1521', fontWeight: 600 }}>{f.live} {f.unit}</td>
                <td style={{ padding: '7px 8px', color: driftColor, borderBottom: '1px solid #0d1521', fontFamily: 'Share Tech Mono' }}>{delta > 0 ? '+' : ''}{delta}</td>
                <td style={{ padding: '7px 8px', color: '#00f0ff', borderBottom: '1px solid #0d1521', fontFamily: 'Share Tech Mono' }}>{f.psi}</td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {/* Mini distribution bars */}
      <div style={{ marginTop: 14 }}>
        <div style={{ fontSize: 9, color: '#8b949e', letterSpacing: 1.5, marginBottom: 8 }}>FEATURE DRIFT MAGNITUDE</div>
        {data.features?.map(f => {
          const driftMag = Math.min(Math.abs((f.live - f.baseline) / f.baseline) * 100, 100);
          const col = driftMag > 15 ? '#f97316' : '#22c55e';
          return (
            <div key={f.name} style={{ marginBottom: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 9, marginBottom: 2, color: '#8b949e' }}>
                <span>{f.name}</span><span style={{ color: col }}>{driftMag.toFixed(1)}%</span>
              </div>
              <div style={{ height: 3, background: '#1e2a3a', borderRadius: 2 }}>
                <div style={{ height: '100%', width: `${driftMag}%`, background: col, borderRadius: 2, transition: 'width 1s ease' }} />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────
// Main App
// ─────────────────────────────────────────────────────────────
export default function App() {
  const [activeTab,  setActiveTab ] = useState('telemetry');
  const [form,       setForm      ] = useState(DEFAULT_FORM);
  const [isLive,     setIsLive    ] = useState(false);
  const [result,     setResult    ] = useState(null);
  const [history,    setHistory   ] = useState([]);
  const [impacts,    setImpacts   ] = useState([]);
  const [perf,       setPerf      ] = useState(null);
  const [online,     setOnline    ] = useState(false);
  const [lightbox,   setLightbox  ] = useState(null);
  const [incident,   setIncident  ] = useState(false);
  const [forecast,   setForecast  ] = useState(null);
  const [drift,      setDrift     ] = useState(null);
  const wsRef = useRef(null);

  // Health check
  useEffect(() => {
    fetch(`${API}/health`).then(r => r.json())
      .then(d => setOnline(d.models_ready)).catch(() => setOnline(false));
  }, []);

  // Fetch per-tab data
  useEffect(() => {
    if (activeTab === 'analysis') {
      fetch(`${API}/performance`).then(r => r.json()).then(setPerf).catch(() => {});
      fetch(`${API}/drift-report`).then(r => r.json()).then(setDrift).catch(() => {});
    }
  }, [activeTab]);

  // Forecast (loaded once on mount)
  useEffect(() => {
    fetch(`${API}/forecast`).then(r => r.json()).then(setForecast)
      .catch(() => setForecast(null));
  }, []);

  const pushHistory = useCallback((label, pred) => {
    setHistory(prev => {
      const next = [...prev, { t: label, severity: pred.severity_index, conf: pred.confidence, level: pred.congestion_level }];
      return next.length > 30 ? next.slice(-30) : next;
    });
  }, []);

  const runPrediction = useCallback(async (data) => {
    try {
      const [predRes, impRes] = await Promise.all([
        fetch(`${API}/predict`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }),
        fetch(`${API}/analyze_impact`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }),
      ]);
      const pred = await predRes.json();
      const imp  = await impRes.json();
      setResult(pred); setImpacts(imp.impacts || []);
      pushHistory(`${data.hour}:00`, pred);
      setOnline(true);
    } catch { setOnline(false); }
  }, [pushHistory]);

  useEffect(() => { if (!isLive) runPrediction(form); }, [form, isLive]);

  useEffect(() => {
    if (!isLive) { wsRef.current?.close(); return; }
    wsRef.current = new WebSocket(WS);
    wsRef.current.onopen  = () => setOnline(true);
    wsRef.current.onerror = () => setOnline(false);
    wsRef.current.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.error) return;
      setForm(data.live_metrics); setResult(data.prediction);
      setIncident(!!data.incident_active);
      const ts = new Date().toLocaleTimeString('en-GB', { hour12: false });
      pushHistory(ts, data.prediction);
      fetch(`${API}/analyze_impact`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data.live_metrics) })
        .then(r => r.json()).then(d => setImpacts(d.impacts || [])).catch(() => {});
    };
    return () => wsRef.current?.close();
  }, [isLive, pushHistory]);

  const handleChange = (name, value) => {
    if (isLive) return;
    setForm(prev => ({ ...prev, [name]: typeof prev[name] === 'number' ? Number(value) : value }));
  };

  const Slider = ({ name, label, min, max, step = 1, fmt = v => v }) => (
    <div className="form-group">
      <div className="form-label"><span>{label}</span><span className="form-val">{fmt(form[name])}</span></div>
      <input type="range" min={min} max={max} step={step} value={form[name]}
        onChange={e => handleChange(name, e.target.value)} disabled={isLive} />
    </div>
  );

  const Select = ({ name, label, options }) => (
    <div className="form-group">
      <div className="form-label">{label}</div>
      <select className="form-select" value={form[name]} disabled={isLive}
        onChange={e => handleChange(name, e.target.value)}>
        {options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </div>
  );

  const lvl = result?.congestion_level;

  const radarData = useMemo(() => impacts.slice(0, 6).map(i => ({
    subject: i.feature.split(' ')[0], value: i.impact, fullMark: 100,
  })), [impacts]);

  return (
    <div className="app">
      {/* Lightbox */}
      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <img src={lightbox} alt="Fullscreen chart" />
          <div style={{ position: 'absolute', top: 20, right: 30, color: '#fff', fontSize: 28, cursor: 'pointer', zIndex: 2 }}>✕</div>
        </div>
      )}

      {/* Nav */}
      <nav className="nav">
        <div className="nav-brand">
          <div className="logo-icon">⬡</div>
          <div>
            <h1>TRAFFICFLOW AI</h1>
            <div style={{ fontSize: 9, color: '#8b949e', letterSpacing: 2, marginTop: -2 }}>v2 · GEOSPATIAL INTELLIGENCE PLATFORM</div>
          </div>
        </div>

        <div className="nav-tabs">
          {[
            { id: 'telemetry',   icon: <Activity size={13}/>,   label: 'LIVE TELEMETRY'  },
            { id: 'geospatial',  icon: <Map size={13}/>,        label: 'GEO HEATMAP'     },
            { id: 'forecast',    icon: <TrendingUp size={13}/>, label: '24H FORECAST'    },
            { id: 'analysis',    icon: <Cpu size={13}/>,        label: 'DEEP ANALYSIS'   },
          ].map(({ id, icon, label }) => (
            <button key={id} className={`nav-tab ${activeTab === id ? 'active' : ''}`} onClick={() => setActiveTab(id)}>
              {icon} {label}
            </button>
          ))}
        </div>

        <div className="nav-status">
          <div className={`status-dot ${online ? '' : 'offline'}`} />
          {online ? 'MODELS ONLINE' : 'OFFLINE'}
          {incident && <span className="incident-badge">⚠ INCIDENT</span>}
        </div>
      </nav>

      <main className="main">

        {/* ═══════════ LIVE TELEMETRY ═══════════ */}
        {activeTab === 'telemetry' && (
          <div className="live-layout">

            {/* Column 1: Controls */}
            <div className="glass controls">
              <div className="ptitle"><Settings2 size={13} /> SENSOR OVERRIDE</div>
              <button className={`live-toggle ${isLive ? 'on' : ''}`} onClick={() => setIsLive(v => !v)}>
                <Radio size={14} />
                {isLive ? <><span>LIVE ACTIVE</span><span className="rec-dot" /></> : 'ENGAGE LIVE STREAM'}
              </button>
              <div className="lock-overlay-wrap">
                {isLive && (
                  <div className="lock-overlay">
                    <span style={{ fontSize: 22 }}>📡</span>
                    <span style={{ fontFamily: 'Share Tech Mono', letterSpacing: 2, fontSize: 11 }}>INGESTING LIVE DATA</span>
                  </div>
                )}
                <Slider name="vehicle_count" label="VEHICLE DENSITY" min={0}  max={3000} fmt={v => `${v} veh`} />
                <Slider name="avg_speed"     label="MEAN VELOCITY"   min={5}  max={130}  step={0.5} fmt={v => `${parseFloat(v).toFixed(1)} km/h`} />
                <Slider name="hour"          label="HOUR OF DAY"     min={0}  max={23}   fmt={v => `${v}:00`} />
                <Slider name="speed_limit"   label="SPEED LIMIT"     min={20} max={120}  step={10}  fmt={v => `${v} km/h`} />
                <Slider name="num_lanes"     label="LANE COUNT"      min={1}  max={6} />
                <div className="form-row">
                  <Select name="weather" label="WEATHER" options={[
                    { value: 'clear',      label: '☀ Clear'      },
                    { value: 'cloudy',     label: '☁ Cloudy'     },
                    { value: 'rain',       label: '🌧 Rain'       },
                    { value: 'heavy_rain', label: '⛈ Heavy Rain'  },
                    { value: 'snow',       label: '❄ Snow'       },
                    { value: 'fog',        label: '🌫 Fog'        },
                  ]} />
                  <Select name="road_type" label="ROAD TYPE" options={[
                    { value: 'arterial',   label: 'Arterial'    },
                    { value: 'highway',    label: 'Highway'     },
                    { value: 'expressway', label: 'Expressway'  },
                    { value: 'local',      label: 'Local'       },
                  ]} />
                </div>
                <div className="form-row">
                  <Select name="accident_nearby" label="ACCIDENT"    options={[{ value: 0, label: 'None' }, { value: 1, label: '⚠ Active' }]} />
                  <Select name="roadwork_active" label="ROADWORK"    options={[{ value: 0, label: 'None' }, { value: 1, label: '🚧 Active' }]} />
                </div>
                <div className="form-row">
                  <Select name="is_weekend"    label="DAY TYPE"      options={[{ value: 0, label: 'Weekday' }, { value: 1, label: 'Weekend' }]} />
                  <Select name="special_event" label="SPECIAL EVENT" options={[{ value: 0, label: 'None' }, { value: 1, label: '🎉 Active' }]} />
                </div>
              </div>
            </div>

            {/* Column 2: Result */}
            <div className="glass result-panel">
              <div className="ptitle"><Zap size={13} /> INFERENCE OUTPUT</div>
              {result ? (
                <>
                  <div style={{ textAlign: 'center', padding: '10px 0' }}>
                    <div className={`result-badge c-${lvl}`}>
                      <div style={{ fontSize: 10, color: '#8b949e', letterSpacing: 2, marginBottom: 4 }}>CONGESTION LEVEL</div>
                      <div style={{ fontSize: 30, fontWeight: 900, fontFamily: 'Share Tech Mono', letterSpacing: 4 }}>{lvl?.toUpperCase()}</div>
                      <div style={{ fontSize: 10, color: '#8b949e', marginTop: 4 }}>
                        Confidence <strong style={{ color: C[lvl] }}>{result.confidence}%</strong>
                        &nbsp;·&nbsp; Severity <strong style={{ color: '#fff' }}>{result.severity_index}/3</strong>
                      </div>
                    </div>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-around', padding: '4px 8px 10px' }}>
                    <Gauge value={result.severity_index}                         max={3}  label="SEVERITY"   color={C[lvl]} />
                    <Gauge value={Math.round(result.confidence / 10)}            max={10} label="CONFIDENCE"  color="#00f0ff" />
                    <Gauge value={Math.min(Math.round(form.vehicle_count / 300), 10)} max={10} label="DENSITY"    color="#a78bfa" />
                  </div>
                  <div style={{ padding: '0 16px 8px' }}>
                    <div style={{ fontSize: 10, color: '#8b949e', letterSpacing: 1.5, marginBottom: 8 }}>CLASS PROBABILITIES</div>
                    <ProbBars probs={result.probabilities} />
                  </div>
                  <div className="chart-box">
                    <div className="chart-title">▷ SEVERITY TIMELINE</div>
                    <ResponsiveContainer width="100%" height={130}>
                      <LineChart data={history} margin={{ top: 5, right: 10, left: -32, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a2a40" />
                        <XAxis dataKey="t" stroke="#475569" fontSize={8} interval="preserveStartEnd" tick={{ fontFamily: 'Share Tech Mono' }} />
                        <YAxis domain={[0, 3.2]} stroke="#475569" fontSize={9} ticks={[0,1,2,3]} tickFormatter={v => ['L','M','H','S'][v]||''} />
                        <Tooltip contentStyle={{ background: 'rgba(10,15,30,0.95)', border: '1px solid #22d3ee', fontSize: 11, borderRadius: 6 }}
                          formatter={v => [['Low','Medium','High','Severe'][Math.round(v)], 'Level']} />
                        <Line type="monotone" dataKey="severity" stroke="#22d3ee" strokeWidth={2.5}
                          dot={false} activeDot={{ r: 5 }} animationDuration={200} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  {/* Next 24h mini forecast */}
                  <div className="chart-box" style={{ paddingTop: 4 }}>
                    <div className="chart-title">▷ 24H MODEL FORECAST</div>
                    <ForecastChart data={forecast} />
                  </div>
                </>
              ) : (
                <div className="waiting"><div style={{ fontSize: 36 }}>📡</div><div>Waiting for sensor data...</div></div>
              )}
            </div>

            {/* Column 3: Factor Analysis */}
            <div className="glass" style={{ padding: 0, minWidth: 0, overflow: 'hidden' }}>
              <div className="ptitle"><BarChart2 size={13} /> FACTOR ANALYSIS</div>
              {impacts.length > 0 ? (
                <div style={{ overflowY: 'auto', maxHeight: 'calc(100vh - 130px)' }}>
                  <div style={{ padding: '0 12px' }}>
                    <ResponsiveContainer width="100%" height={195}>
                      <BarChart layout="vertical" data={impacts} margin={{ left: 8, right: 28, top: 5, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
                        <XAxis type="number" stroke="#475569" fontSize={9} />
                        <YAxis type="category" dataKey="feature" stroke="#38bdf8" fontSize={9} width={100} />
                        <Tooltip contentStyle={{ background: 'rgba(10,15,30,0.95)', border: '1px solid #22d3ee', fontSize: 11 }}
                          formatter={v => [`${v}%`, 'Impact']} />
                        <Bar dataKey="impact" radius={[0, 4, 4, 0]}>
                          {impacts.map((_, i) => (
                            <Cell key={i} fill={i === 0 ? '#ef4444' : i === 1 ? '#f97316' : i <= 3 ? '#eab308' : '#22d3ee'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  {radarData.length >= 3 && (
                    <div style={{ padding: '0 8px' }}>
                      <div className="chart-title" style={{ paddingLeft: 4 }}>▷ RISK RADAR</div>
                      <ResponsiveContainer width="100%" height={170}>
                        <RadarChart data={radarData}>
                          <PolarGrid stroke="#1e2a3a" />
                          <PolarAngleAxis dataKey="subject" tick={{ fill: '#8b949e', fontSize: 8 }} />
                          <PolarRadiusAxis angle={30} domain={[0, 100]} tick={false} axisLine={false} />
                          <Radar name="Impact" dataKey="value" stroke="#00f0ff" fill="#00f0ff" fillOpacity={0.2} animationDuration={400} />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>
                  )}

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, padding: '4px 12px 16px' }}>
                    <StatCard label="LIVE SPEED"  value={parseFloat(form.avg_speed).toFixed(1)} unit="km/h" color="#22d3ee" />
                    <StatCard label="VEHICLES"    value={form.vehicle_count}    unit="veh"  color="#a78bfa" />
                    <StatCard label="HOUR"        value={`${form.hour}:00`}     unit=""     color="#f97316" />
                    <StatCard label="LANES"       value={form.num_lanes}        unit=""     color="#22c55e" />
                  </div>
                </div>
              ) : (
                <div className="waiting" style={{ height: 180 }}><span style={{ color: '#555' }}>Adjust parameters...</span></div>
              )}
            </div>
          </div>
        )}

        {/* ═══════════ GEOSPATIAL HEATMAP ═══════════ */}
        {activeTab === 'geospatial' && (
          <div style={{ height: 'calc(100vh - 104px)', padding: '0 0 8px' }}>
            <GeospatialMap />
          </div>
        )}

        {/* ═══════════ 24H FORECAST ═══════════ */}
        {activeTab === 'forecast' && (
          <div className="forecast-layout">
            <div className="glass" style={{ padding: 0 }}>
              <div className="ptitle"><TrendingUp size={13} /> 24-HOUR CONGESTION FORECAST</div>
              <div style={{ padding: '8px 16px 4px', fontSize: 10, color: '#8b949e' }}>
                Model-driven hourly prediction · Central London · Arterial Road · Weather: Clear
              </div>
              <div style={{ padding: '0 16px 16px' }}>
                {forecast ? (
                  <>
                    <ResponsiveContainer width="100%" height={280}>
                      <ComposedChart data={forecast} margin={{ top: 10, right: 20, left: -25, bottom: 10 }}>
                        <defs>
                          <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%"   stopColor="#22d3ee" stopOpacity={0.4} />
                            <stop offset="100%" stopColor="#22d3ee" stopOpacity={0.02} />
                          </linearGradient>
                          <linearGradient id="volGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="0%"   stopColor="#a78bfa" stopOpacity={0.5} />
                            <stop offset="100%" stopColor="#a78bfa" stopOpacity={0.05} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1a2a40" />
                        <XAxis dataKey="label" stroke="#475569" fontSize={10} tick={{ fontFamily: 'Share Tech Mono' }} />
                        <YAxis yAxisId="sev"  domain={[0, 3.5]}  stroke="#22d3ee" fontSize={9} orientation="left"  ticks={[0,1,2,3]} tickFormatter={v => ['Low','Med','High','Sev'][v]||''} width={35} />
                        <YAxis yAxisId="vol"  domain={[0, 1100]} stroke="#a78bfa" fontSize={9} orientation="right" tickFormatter={v => `${v}`} width={40} />
                        <Tooltip
                          contentStyle={{ background: 'rgba(10,15,30,0.95)', border: '1px solid #22d3ee', fontSize: 11, borderRadius: 6 }}
                          formatter={(v, n) => {
                            if (n === 'severity')     return [['Low','Medium','High','Severe'][Math.round(v)], 'Congestion'];
                            if (n === 'vehicle_count') return [`${v} veh`, 'Volume'];
                            if (n === 'avg_speed')     return [`${v} km/h`, 'Speed'];
                            return [v, n];
                          }}
                        />
                        <ReferenceLine yAxisId="sev" y={2} stroke="#f97316" strokeDasharray="6 3" strokeWidth={1.5} label={{ value: 'HIGH', position: 'right', fill: '#f97316', fontSize: 9 }} />
                        <ReferenceLine yAxisId="sev" y={3} stroke="#ef4444" strokeDasharray="6 3" strokeWidth={1.5} label={{ value: 'SEV',  position: 'right', fill: '#ef4444', fontSize: 9 }} />
                        <Area yAxisId="vol" type="monotone" dataKey="vehicle_count" fill="url(#volGrad)" stroke="#a78bfa" strokeWidth={1.5} dot={false} />
                        <Line yAxisId="sev" type="monotone" dataKey="severity" stroke="#22d3ee" strokeWidth={3}
                          dot={d => <circle key={d.index} cx={d.cx} cy={d.cy} r={5} fill={FORECAST_CMAP(Math.round(d.payload?.severity || 0))} stroke="#0d1117" strokeWidth={2} />}
                          activeDot={{ r: 7 }} animationDuration={800} />
                      </ComposedChart>
                    </ResponsiveContainer>

                    {/* Hour cards */}
                    <div className="forecast-cards">
                      {forecast.filter(f => [6,7,8,9,12,15,17,18,19,20,22,23].includes(f.hour)).map(f => (
                        <div key={f.hour} className="forecast-card" style={{ borderColor: `${C[f.congestion]}44` }}>
                          <div style={{ fontSize: 10, color: '#8b949e', fontFamily: 'Share Tech Mono' }}>{f.label}</div>
                          <div style={{ fontSize: 13, fontWeight: 700, color: C[f.congestion], marginTop: 4 }}>{f.congestion}</div>
                          <div style={{ fontSize: 9, color: '#8b949e', marginTop: 2 }}>{f.avg_speed} km/h</div>
                          <div style={{ height: 3, background: '#1e2a3a', borderRadius: 2, marginTop: 5 }}>
                            <div style={{ height: '100%', width: `${(f.severity / 3) * 100}%`, background: C[f.congestion], borderRadius: 2 }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="waiting"><span>Loading forecast model...</span></div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* ═══════════ DEEP ANALYSIS ═══════════ */}
        {activeTab === 'analysis' && (
          <div className="deep-layout">
            <div className="deep-top">
              <div className="glass deep-box">
                <div className="ptitle"><BarChart2 size={13} /> MODEL PERFORMANCE</div>
                {perf ? (
                  <table className="perf-table">
                    <thead><tr><th>Model</th><th>Train</th><th>Val</th><th>Test Acc</th><th>F1</th></tr></thead>
                    <tbody>
                      {Object.entries(perf).sort((a, b) => b[1].f1 - a[1].f1).map(([name, vals], i) => (
                        <tr key={name}>
                          <td style={{ color: i === 0 ? '#22d3ee' : '#94a3b8' }}>{name}</td>
                          <td>{(vals.train * 100).toFixed(1)}%</td>
                          <td>{(vals.val * 100).toFixed(1)}%</td>
                          <td className={i === 0 ? 'best' : ''}>{(vals.test * 100).toFixed(1)}%</td>
                          <td className={i === 0 ? 'best' : ''}>{vals.f1.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                ) : <div className="img-missing"><span>Run train.py for metrics</span></div>}
              </div>
              <div className="glass deep-box">
                <div className="ptitle"><Shield size={13} /> DRIFT DETECTION (EVIDENTLY-STYLE)</div>
                <DriftPanel data={drift} />
              </div>
            </div>

            <div className="deep-bottom">
              <div className="glass deep-box">
                <div className="ptitle">CONFUSION MATRICES</div>
                <AnalyticsImage src={`${API}/models/confusion_matrices.png`} alt="Confusion" onZoom={setLightbox} />
              </div>
              <div className="glass deep-box">
                <div className="ptitle">FEATURE IMPORTANCES</div>
                <AnalyticsImage src={`${API}/models/feature_importance.png`} alt="Features" onZoom={setLightbox} />
              </div>
              <div className="glass deep-box">
                <div className="ptitle">SHAP — MEAN |VALUE|</div>
                <AnalyticsImage src={`${API}/models/shap_bar.png`} alt="SHAP Bar" onZoom={setLightbox} />
              </div>
            </div>

            <div className="deep-top">
              <div className="glass deep-box">
                <div className="ptitle">SHAP BEESWARM (BY CLASS)</div>
                <AnalyticsImage src={`${API}/models/shap_beeswarm.png`} alt="SHAP Beeswarm" onZoom={setLightbox} />
              </div>
              <div className="glass deep-box">
                <div className="ptitle">HOURLY CONGESTION PATTERNS</div>
                <AnalyticsImage src={`${API}/models/hourly_patterns.png`} alt="Hourly" onZoom={setLightbox} />
              </div>
            </div>
          </div>
        )}
      </main>

      <footer style={{ textAlign: 'center', padding: '8px 0', fontSize: 10, color: '#30363d', borderTop: '1px solid #161b22' }}>
        TrafficFlow AI v2 · Geospatial Intelligence · XGBoost 99.93% · Live WebSocket · Optuna HPO
      </footer>
    </div>
  );
}
