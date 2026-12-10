import { FAULT_LABEL, pct, severityOf } from "../lib/format";
import type { Telemetry } from "../lib/api";

const ICON = { good: "✓", warning: "!", critical: "✕", unknown: "?" } as const;
const TEXT = { good: "Healthy", warning: "Possible fault", critical: "Fault detected", unknown: "No diagnosis" } as const;

export function HealthCard({ latest, modelBackend }: { latest: Telemetry | null; modelBackend?: string }) {
  const sev = severityOf(latest?.fault_class, latest?.confidence);
  const running = latest?.running ?? false;
  return (
    <section className={`card health sev-${running ? sev : "unknown"}`} aria-live="polite">
      <div className="card-title">Bearing condition</div>
      <div className="health-main">
        <span className="health-icon" aria-hidden>
          {running ? ICON[sev] : "■"}
        </span>
        <div>
          <div className="health-status">{running ? TEXT[sev] : "Motor stopped"}</div>
          <div className="health-detail">
            {running && latest?.fault_class
              ? `${FAULT_LABEL[latest.fault_class] ?? latest.fault_class} · ${pct(latest.confidence)} model confidence`
              : "No vibration to diagnose"}
          </div>
        </div>
      </div>
      {modelBackend && (
        <div className="muted small">
          Model: {modelBackend === "envelope-heuristic" ? "envelope analysis (demo fallback)" : "CNN+LSTM+Transformer+Hybrid stacking ensemble"}
        </div>
      )}
    </section>
  );
}
