import { useState } from "react";
import { api, FAULTS, type Command, type FaultClass } from "../lib/api";
import { FAULT_LABEL, timeOf } from "../lib/format";

interface Props {
  deviceId: string;
  running: boolean;
  setpoint?: number;
  commands: Command[];
  demo: boolean;
  injected: FaultClass;
  onInject: (f: FaultClass) => void;
  onError: (msg: string) => void;
}

export function ControlPanel({ deviceId, running, setpoint, commands, demo, injected, onInject, onError }: Props) {
  const [freq, setFreq] = useState(setpoint ?? 50);
  const [busy, setBusy] = useState(false);

  const send = async (action: Command["action"], value?: number) => {
    setBusy(true);
    try {
      await api.command(deviceId, action, value);
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card controls">
      <div className="card-title">Motor control</div>
      <div className="row">
        <button className="btn" disabled={busy || running} onClick={() => send("start")}>
          ▶ Start
        </button>
        <button className="btn danger" disabled={busy || !running} onClick={() => send("stop")}>
          ■ Stop
        </button>
        <button className="btn ghost" disabled={busy} onClick={() => send("reset_fault")}>
          ↺ Reset fault
        </button>
      </div>
      <label className="freq">
        <span>
          VFD frequency <strong>{freq.toFixed(0)} Hz</strong>
        </span>
        <input type="range" min={10} max={60} step={1} value={freq} onChange={(e) => setFreq(Number(e.target.value))} />
        <button className="btn ghost" disabled={busy} onClick={() => send("set_frequency", freq)}>
          Apply
        </button>
      </label>

      {demo && (
        <fieldset className="inject">
          <legend>Inject a bearing fault (virtual motor)</legend>
          <div className="seg">
            {FAULTS.map((f) => (
              <button key={f} className={`seg-btn ${injected === f ? "on" : ""}`} aria-pressed={injected === f} onClick={() => onInject(f)}>
                {FAULT_LABEL[f]}
              </button>
            ))}
          </div>
        </fieldset>
      )}

      <div className="card-title sub">Command log</div>
      <ul className="log">
        {commands.length === 0 && <li className="muted">No commands sent yet</li>}
        {commands.slice(0, 6).map((c) => (
          <li key={c.id}>
            <span className={`pill ${c.status}`}>{c.status}</span>
            <span>
              {c.action.replace("_", " ")}
              {c.value != null ? ` → ${c.value} Hz` : ""}
            </span>
            <span className="muted">{timeOf(c.created_at)}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
