import { FAULT_LABEL, pct } from "../lib/format";

/** Class probabilities as one-hue horizontal bars, labelled directly. */
export function ProbabilityBars({ probabilities }: { probabilities: Record<string, number> | null }) {
  const rows = Object.entries(probabilities ?? {}).sort((a, b) => b[1] - a[1]);
  return (
    <section className="card">
      <div className="card-title">Class probabilities</div>
      {rows.length === 0 ? (
        <div className="empty">No prediction yet</div>
      ) : (
        <ul className="bars">
          {rows.map(([cls, p]) => (
            <li key={cls} title={`${FAULT_LABEL[cls] ?? cls}: ${(p * 100).toFixed(1)}%`}>
              <span className="bar-label">{FAULT_LABEL[cls] ?? cls}</span>
              <span className="bar-track">
                <span className="bar-fill" style={{ width: `${Math.max(p * 100, 0.5)}%` }} />
              </span>
              <span className="bar-value">{pct(p)}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
