import type { CycleRow, CycleSummary } from "../lib/api";
import { FAULT_LABEL, fmt, pct, severityOf } from "../lib/format";

export function HistoryPanel({ rows, summary }: { rows: CycleRow[] | null; summary: CycleSummary | null }) {
  const total = summary?.total ?? 0;
  const faults = total - (summary?.by_class.Normal ?? 0);
  return (
    <section className="card history">
      <div className="history-head">
        <div className="card-title">Inference log</div>
        <div className="muted small">
          {total} cycles in 24 h · {faults} flagged ({total ? Math.round((100 * faults) / total) : 0}%)
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Time</th>
              <th>Diagnosis</th>
              <th className="num">Confidence</th>
              <th className="num">Vib. RMS (g)</th>
              <th className="num">u<sub>c</sub> (g)</th>
              <th className="num">Temp (°C)</th>
            </tr>
          </thead>
          <tbody>
            {(rows ?? []).map((r) => (
              <tr key={r.cycle_uuid}>
                <td>{new Date(r.recorded_at).toLocaleTimeString()}</td>
                <td>
                  <span className={`dot-status sev-${severityOf(r.fault_class, r.confidence)}`} aria-hidden />
                  {FAULT_LABEL[r.fault_class ?? ""] ?? "–"}
                </td>
                <td className="num">{pct(r.confidence)}</td>
                <td className="num">{fmt(r.vibration_rms_g, 3)}</td>
                <td className="num">{fmt(r.combined_uncertainty, 5)}</td>
                <td className="num">{fmt(r.temperature_c, 1)}</td>
              </tr>
            ))}
            {rows?.length === 0 && (
              <tr>
                <td colSpan={6} className="muted">
                  No cycles recorded yet
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
