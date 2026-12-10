import { useCallback, useEffect, useRef, useState } from "react";
import { api, type FaultClass, type Prediction } from "./lib/api";
import { usePolling } from "./lib/usePolling";
import { HealthCard } from "./components/HealthCard";
import { MetricTile } from "./components/MetricTile";
import { ProbabilityBars } from "./components/ProbabilityBars";
import { TrendChart } from "./components/TrendChart";
import { ControlPanel } from "./components/ControlPanel";
import { HistoryPanel } from "./components/HistoryPanel";

// ?device=<id> watches a real edge device; otherwise each visitor gets their own virtual motor.
function demoDeviceId(): string {
  const key = "dt-demo-device";
  const existing = sessionStorage.getItem(key);
  if (existing) return existing;
  const id = `sim-${Math.random().toString(36).slice(2, 8)}`;
  sessionStorage.setItem(key, id);
  return id;
}
const DEVICE_ID = new URLSearchParams(window.location.search).get("device") ?? demoDeviceId();
const DEMO = DEVICE_ID.startsWith("sim-");
const TICK_MS = 2000;

export default function App() {
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [injected, setInjected] = useState<FaultClass>("Normal");
  const [toast, setToast] = useState<string | null>(null);
  const pendingFault = useRef<FaultClass | null>(null);

  const health = usePolling(api.health, 15000);
  const device = usePolling(() => api.device(DEVICE_ID), TICK_MS);
  const cycles = usePolling(() => api.cycles(12), 5000);
  const summary = usePolling(() => api.summary(24), 10000);

  // Demo mode: advance the server-side virtual motor once per tick.
  const simulateTick = useCallback(async () => {
    const fault = pendingFault.current ?? undefined;
    pendingFault.current = null;
    const res = await api.simulate({ device_id: DEVICE_ID, fault });
    setInjected(res.injected_fault);
    if (res.prediction) setPrediction(res.prediction);
    return res;
  }, []);
  usePolling(simulateTick, TICK_MS, DEMO);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 4000);
    return () => clearTimeout(t);
  }, [toast]);

  const latest = device.data?.latest ?? null;
  const history = device.data?.history ?? [];
  const series = (key: "temperature" | "current" | "vibration_rms" | "rpm") =>
    history.filter((h) => typeof h[key] === "number").map((h) => ({ t: h.received_at, v: h[key] as number }));
  const u = latest?.uncertainty ?? prediction?.uncertainty ?? null;
  const connecting = !health.data && !!health.error;
  const offline = latest && latest.online === false;

  return (
    <div className="app">
      <header className="top">
        <div>
          <h1>Induction Motor Digital Twin</h1>
          <p className="muted">
            Bearing-fault diagnosis with GUM measurement uncertainty · device <code>{DEVICE_ID}</code>
            {DEMO && <span className="badge">virtual motor</span>}
          </p>
        </div>
        <div className="status-row">
          <span className={`conn ${health.data ? "ok" : "down"}`}>
            <span aria-hidden>{health.data ? "●" : "○"}</span> API {health.data ? `v${health.data.version}` : "unreachable"}
          </span>
          {health.data && <span className="conn ok">Storage: {health.data.storage}</span>}
          {latest && (
            <span className={`conn ${latest.online ? "ok" : "down"}`}>
              Device {latest.online ? "online" : `offline (${Math.round(latest.age_s ?? 0)} s)`}
            </span>
          )}
        </div>
      </header>

      {connecting && (
        <div className="banner" role="status">
          Waking the API server. Free hosting sleeps when idle, so the first request can take up to a minute.
        </div>
      )}
      {offline && !DEMO && <div className="banner" role="status">No telemetry from this device for over 10 seconds.</div>}

      <section className="tiles" aria-label="Live readings">
        <MetricTile label="Speed" value={latest?.rpm} unit="rpm" digits={0} />
        <MetricTile label="Current" value={latest?.current} unit="A" digits={2} uncertainty={u?.current?.expanded_uncertainty} />
        <MetricTile label="Voltage" value={latest?.voltage} unit="V" digits={1} uncertainty={u?.voltage?.expanded_uncertainty} />
        <MetricTile label="Frequency" value={latest?.frequency} unit="Hz" digits={2} uncertainty={u?.frequency?.expanded_uncertainty} />
        <MetricTile label="Temperature" value={latest?.temperature} unit="°C" digits={2} uncertainty={u?.temperature?.expanded_uncertainty} />
        <MetricTile label="Vibration RMS" value={latest?.vibration_rms} unit="g" digits={3} uncertainty={u?.vibration?.expanded_uncertainty} />
      </section>

      <div className="grid">
        <div className="col">
          <HealthCard latest={latest} modelBackend={health.data?.model_backend} />
          <ProbabilityBars probabilities={latest?.running ? (prediction?.probabilities ?? null) : null} />
          {prediction && (
            <section className="card small">
              <div className="card-title">Signal features</div>
              <dl className="kv">
                <dt>Kurtosis</dt>
                <dd>{prediction.signal.kurtosis.toFixed(2)}</dd>
                <dt>Crest factor</dt>
                <dd>{prediction.signal.crest_factor.toFixed(2)}</dd>
                <dt>Peak</dt>
                <dd>{prediction.signal.peak.toFixed(3)} g</dd>
                <dt>Inference latency</dt>
                <dd>{prediction.latency_ms.toFixed(1)} ms</dd>
              </dl>
            </section>
          )}
        </div>
        <div className="col wide">
          <div className="charts">
            <TrendChart title="Vibration RMS" unit="g" digits={3} points={series("vibration_rms")} band={u?.vibration?.expanded_uncertainty} />
            <TrendChart title="Winding temperature" unit="°C" digits={1} points={series("temperature")} band={u?.temperature?.expanded_uncertainty} />
            <TrendChart title="Motor current" unit="A" digits={2} points={series("current")} band={u?.current?.expanded_uncertainty} />
            <TrendChart title="Shaft speed" unit="rpm" digits={0} points={series("rpm")} />
          </div>
          <HistoryPanel rows={cycles.data} summary={summary.data} />
        </div>
        <div className="col">
          <ControlPanel
            deviceId={DEVICE_ID}
            running={latest?.running ?? false}
            setpoint={latest?.frequency_setpoint}
            commands={device.data?.commands ?? []}
            demo={DEMO}
            injected={injected}
            onInject={(f) => {
              pendingFault.current = f;
              setInjected(f);
            }}
            onError={setToast}
          />
        </div>
      </div>

      <footer className="muted small">
        Measurement uncertainty follows the GUM: U = k·√(u<sub>A</sub>² + u<sub>B</sub>²), k = 2. Model confidence is
        reported separately and is not a measurement uncertainty.
      </footer>
      {toast && (
        <div className="toast" role="alert">
          {toast}
        </div>
      )}
    </div>
  );
}
