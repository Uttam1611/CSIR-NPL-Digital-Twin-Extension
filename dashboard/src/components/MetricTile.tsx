import { fmt } from "../lib/format";

interface Props {
  label: string;
  value: number | null | undefined;
  unit: string;
  digits?: number;
  uncertainty?: number | null;
  hint?: string;
}

export function MetricTile({ label, value, unit, digits = 1, uncertainty, hint }: Props) {
  return (
    <div className="tile" title={hint}>
      <div className="tile-label">{label}</div>
      <div className="tile-value">
        {fmt(value, digits)}
        <span className="tile-unit">{unit}</span>
      </div>
      <div className="tile-sub">{uncertainty != null ? `U = ±${fmt(uncertainty, digits + 2)} (k=2)` : " "}</div>
    </div>
  );
}
