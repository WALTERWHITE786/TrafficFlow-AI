import React, { useState, useEffect, useMemo, useCallback, useRef } from 'react';
import DeckGL from '@deck.gl/react';
import { PathLayer, ScatterplotLayer, TextLayer } from '@deck.gl/layers';
import Map from 'react-map-gl/maplibre';

const INITIAL_VIEW_STATE = {
  longitude: -0.115,
  latitude: 51.505,
  zoom: 13,
  pitch: 45,
  bearing: -10,
};

const MAP_STYLE = 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';

const CONGESTION_COLORS = {
  Low:    [30, 220, 120, 220],
  Medium: [240, 200, 40, 220],
  High:   [240, 100, 40, 220],
  Severe: [220, 30, 60, 220],
};

const CONGESTION_LABEL_COLOR = {
  Low:    [30, 220, 120],
  Medium: [240, 200, 40],
  High:   [240, 100, 40],
  Severe: [220, 30, 60],
};

function getColor(level) {
  return CONGESTION_COLORS[level] || [100, 100, 100, 180];
}

export default function GeospatialMap() {
  const [network, setNetwork]       = useState([]);
  const [liveTraffic, setLiveTraffic] = useState({});
  const [hoveredSeg, setHoveredSeg] = useState(null);
  const [stats, setStats]           = useState({ Low: 0, Medium: 0, High: 0, Severe: 0, total: 0 });
  const [tooltip, setTooltip]       = useState(null);
  const [lastUpdate, setLastUpdate] = useState('—');
  const intervalRef = useRef(null);

  // Load topology once
  useEffect(() => {
    fetch('/network-topology')
      .then(r => r.json())
      .then(data => setNetwork(Array.isArray(data) ? data : []))
      .catch(err => console.error('[Map] topology error', err));
  }, []);

  // Poll live traffic every 2s
  useEffect(() => {
    const fetchLive = () => {
      fetch('/live-traffic-map')
        .then(r => r.json())
        .then(data => {
          if (!Array.isArray(data)) return;
          const map = {};
          const counts = { Low: 0, Medium: 0, High: 0, Severe: 0 };
          data.forEach(t => {
            map[t.segment_id] = t;
            if (counts[t.congestion] !== undefined) counts[t.congestion]++;
          });
          setLiveTraffic(map);
          setStats({ ...counts, total: data.length });
          setLastUpdate(new Date().toLocaleTimeString('en-GB', { hour12: false }));
        })
        .catch(err => console.error('[Map] live traffic error', err));
    };
    fetchLive();
    intervalRef.current = setInterval(fetchLive, 2000);
    return () => clearInterval(intervalRef.current);
  }, []);

  // Merged path data — recomputed only when traffic or network changes
  const pathData = useMemo(() => {
    if (!network.length) return [];
    return network.map(seg => {
      const live = liveTraffic[seg.segment_id] || { congestion: 'Low', speed: seg.speed_limit };
      return { ...seg, congestion: live.congestion, liveSpeed: live.speed };
    });
  }, [network, liveTraffic]);

  // Node centers for dot overlay
  const nodeDots = useMemo(() => {
    if (!network.length) return [];
    const seen = new Set();
    const pts = [];
    network.forEach(seg => {
      const startKey = `${seg.path[0][0].toFixed(5)},${seg.path[0][1].toFixed(5)}`;
      if (!seen.has(startKey)) {
        seen.add(startKey);
        const live = liveTraffic[seg.start_node] ? liveTraffic[seg.start_node].congestion : 'Low';
        pts.push({ position: seg.path[0], congestion: live, id: seg.start_node });
      }
    });
    return pts;
  }, [network, liveTraffic]);

  const layers = useMemo(() => [
    // Road paths
    new PathLayer({
      id: 'road-network',
      data: pathData,
      pickable: true,
      widthMinPixels: 2,
      widthMaxPixels: 12,
      getPath: d => d.path,
      getColor: d => getColor(d.congestion),
      getWidth: d => (d.num_lanes || 1) * 3,
      jointRounded: true,
      capRounded: true,
      onHover: info => {
        if (info.object) {
          setHoveredSeg(info.object);
          setTooltip({ x: info.x, y: info.y, obj: info.object });
        } else {
          setHoveredSeg(null);
          setTooltip(null);
        }
      },
      updateTriggers: { getColor: [liveTraffic] },
    }),
    // Junction dots
    new ScatterplotLayer({
      id: 'junction-dots',
      data: nodeDots,
      getPosition: d => d.position,
      getFillColor: d => getColor(d.congestion),
      getRadius: 8,
      radiusMinPixels: 3,
      radiusMaxPixels: 8,
      pickable: false,
      updateTriggers: { getFillColor: [liveTraffic] },
    }),
  ], [pathData, nodeDots, liveTraffic]);

  const pct = (key) => stats.total ? ((stats[key] / stats.total) * 100).toFixed(0) : 0;

  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', borderRadius: '12px', overflow: 'hidden', background: '#0d1117' }}>
      <DeckGL
        initialViewState={INITIAL_VIEW_STATE}
        controller={{ dragRotate: true, scrollZoom: true }}
        layers={layers}
        getCursor={() => hoveredSeg ? 'pointer' : 'grab'}
      >
        <Map mapStyle={MAP_STYLE} />
      </DeckGL>

      {/* ── Floating Tooltip ── */}
      {tooltip && (
        <div style={{
          position: 'absolute', left: tooltip.x + 12, top: tooltip.y - 10,
          background: 'rgba(10,20,35,0.95)', border: `1px solid ${CONGESTION_LABEL_COLOR[tooltip.obj.congestion]?.join(',') ? `rgb(${CONGESTION_LABEL_COLOR[tooltip.obj.congestion].join(',')})` : '#00f0ff'}`,
          borderRadius: 8, padding: '10px 14px', pointerEvents: 'none',
          color: '#e6edf3', fontSize: 12, backdropFilter: 'blur(10px)', zIndex: 99,
          boxShadow: '0 4px 20px rgba(0,0,0,0.5)',
        }}>
          <div style={{ fontWeight: 700, letterSpacing: 1, marginBottom: 4, color: '#00f0ff' }}>
            SEGMENT {tooltip.obj.segment_id}
          </div>
          <div>Type: <strong style={{ color: '#e6edf3' }}>{tooltip.obj.road_type?.toUpperCase()}</strong></div>
          <div>Lanes: <strong>{tooltip.obj.num_lanes}</strong> &nbsp;|&nbsp; Limit: <strong>{tooltip.obj.speed_limit} km/h</strong></div>
          <div>Live Speed: <strong style={{ color: `rgb(${CONGESTION_LABEL_COLOR[tooltip.obj.congestion]?.join(',')})` }}>{tooltip.obj.liveSpeed?.toFixed(1)} km/h</strong></div>
          <div style={{ marginTop: 4 }}>Status: <strong style={{ color: `rgb(${CONGESTION_LABEL_COLOR[tooltip.obj.congestion]?.join(',')})` }}>{tooltip.obj.congestion?.toUpperCase()}</strong></div>
        </div>
      )}

      {/* ── Info Panel ── */}
      <div style={{
        position: 'absolute', top: 16, left: 16,
        background: 'rgba(10,20,35,0.9)', border: '1px solid rgba(0,240,255,0.3)',
        borderRadius: 10, padding: '14px 18px', color: '#e6edf3',
        backdropFilter: 'blur(12px)', minWidth: 200, zIndex: 10,
        boxShadow: '0 4px 30px rgba(0,0,0,0.4)',
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <span style={{ fontSize: 16 }}>🗺</span>
          <h3 style={{ margin: 0, fontSize: 13, letterSpacing: 2, color: '#00f0ff', fontFamily: 'Share Tech Mono, monospace' }}>GEOSPATIAL FEED</h3>
        </div>
        <div style={{ fontSize: 10, color: '#8b949e', marginBottom: 10 }}>Central London · {network.length} segments · Live</div>

        {/* Live stats bars */}
        {['Severe', 'High', 'Medium', 'Low'].map(lvl => (
          <div key={lvl} style={{ marginBottom: 6 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 2, color: '#aaa' }}>
              <span style={{ color: `rgb(${CONGESTION_LABEL_COLOR[lvl].join(',')})` }}>{lvl}</span>
              <span>{stats[lvl]} ({pct(lvl)}%)</span>
            </div>
            <div style={{ height: 4, background: '#1e2a3a', borderRadius: 2, overflow: 'hidden' }}>
              <div style={{
                height: '100%', borderRadius: 2,
                width: `${pct(lvl)}%`,
                background: `rgb(${CONGESTION_LABEL_COLOR[lvl].join(',')})`,
                transition: 'width 0.8s ease',
              }} />
            </div>
          </div>
        ))}

        <div style={{ marginTop: 10, fontSize: 10, color: '#8b949e', borderTop: '1px solid #1e2a3a', paddingTop: 8 }}>
          ⟳ Updated: {lastUpdate}
        </div>
      </div>

      {/* ── Legend ── */}
      <div style={{
        position: 'absolute', bottom: 20, right: 16,
        background: 'rgba(10,20,35,0.9)', border: '1px solid rgba(0,240,255,0.2)',
        borderRadius: 8, padding: '10px 14px', backdropFilter: 'blur(12px)', zIndex: 10,
      }}>
        <div style={{ fontSize: 10, color: '#8b949e', marginBottom: 6, letterSpacing: 1 }}>CONGESTION SCALE</div>
        {['Low', 'Medium', 'High', 'Severe'].map(lvl => (
          <div key={lvl} style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
            <div style={{ width: 28, height: 4, borderRadius: 2, background: `rgb(${CONGESTION_LABEL_COLOR[lvl].join(',')})` }} />
            <span style={{ fontSize: 10, color: '#e6edf3' }}>{lvl}</span>
          </div>
        ))}
        <div style={{ marginTop: 8, fontSize: 9, color: '#555' }}>Hover road for details</div>
      </div>
    </div>
  );
}
