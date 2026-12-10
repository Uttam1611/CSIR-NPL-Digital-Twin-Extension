import { useMemo, useState } from "react";
import { fmt, timeOf } from "../lib/format";

interface Point {
  t: number; // epoch seconds
  v: number;
}

interface Props {
  title: string;
  unit: string;
  points: Point[];
  digits?: number;
  band?: number | null; // ± expanded uncertainty around the latest value
}

const W = 360;
const H = 140;
const PAD = { top: 12, right: 12, bottom: 22, left: 40 };

function niceTicks(min: number, max: number, count = 3): number[] {
  if (min === max) return [min];
  const step = (max - min) / count;
  return Array.from({ length: count + 1 }, (_, i) => min + i * step);
}

/** Single-series line chart with a crosshair tooltip. */
export function TrendChart({ title, unit, points, digits = 1, band }: Props) {
  const [hover, setHover] = useState<number | null>(null);

  const geo = useMemo(() => {
    if (points.length < 2) return null;
    const t0 = points[0].t;
    const t1 = points[points.length - 1].t;
    let lo = Math.min(...points.map((p) => p.v));
    let hi = Math.max(...points.map((p) => p.v));
    const pad = (hi - lo) * 0.15 || Math.abs(hi) * 0.05 || 1;
    lo -= pad;
    hi += pad;
    const x = (t: number) => PAD.left + ((t - t0) / (t1 - t0 || 1)) * (W - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + (1 - (v - lo) / (hi - lo)) * (H - PAD.top - PAD.bottom);
    const path = points.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
    // Enough decimals that neighbouring ticks never print the same label.
    const step = (hi - lo) / 3;
    const tickDigits = Math.max(digits, Math.min(6, Math.ceil(-Math.log10(step)) + 1));
    return { x, y, path, ticks: niceTicks(lo, hi), t0, t1, tickDigits };
  }, [points, digits]);

  const latest = points.at(-1);
  const hovered = hover !== null ? points[hover] : null;

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!geo) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * W;
    let best = 0;
    for (let i = 1; i < points.length; i++) {
      if (Math.abs(geo.x(points[i].t) - px) < Math.abs(geo.x(points[best].t) - px)) best = i;
    }
    setHover(best);
  };

  return (
    <figure className="card chart" aria-label={`${title} trend`}>
      <figcaption>
        <span className="card-title">{title}</span>
        <span className="chart-latest">
          {fmt(latest?.v, digits)} <small>{unit}</small>
          {band ? <small className="muted"> ± {fmt(band, digits + 1)}</small> : null}
        </span>
      </figcaption>
      {geo ? (
        <svg
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`${title}, last ${points.length} readings`}
          onPointerMove={onMove}
          onPointerLeave={() => setHover(null)}
        >
          {geo.ticks.map((v) => (
            <g key={v}>
              <line className="grid" x1={PAD.left} x2={W - PAD.right} y1={geo.y(v)} y2={geo.y(v)} />
              <text className="tick" x={PAD.left - 6} y={geo.y(v) + 3} textAnchor="end">
                {fmt(v, geo.tickDigits)}
              </text>
            </g>
          ))}
          <text className="tick" x={PAD.left} y={H - 6}>
            {timeOf(geo.t0)}
          </text>
          <text className="tick" x={W - PAD.right} y={H - 6} textAnchor="end">
            {timeOf(geo.t1)}
          </text>
          <path className="line" d={geo.path} />
          {latest && <circle className="dot" cx={geo.x(latest.t)} cy={geo.y(latest.v)} r={4} />}
          {hovered && (
            <g>
              <line className="crosshair" x1={geo.x(hovered.t)} x2={geo.x(hovered.t)} y1={PAD.top} y2={H - PAD.bottom} />
              <circle className="dot" cx={geo.x(hovered.t)} cy={geo.y(hovered.v)} r={4} />
            </g>
          )}
        </svg>
      ) : (
        <div className="empty">Waiting for data…</div>
      )}
      {hovered && geo && (
        <div
          className="tooltip"
          style={{ left: `${(geo.x(hovered.t) / W) * 100}%` }}
          role="status"
        >
          <strong>
            {fmt(hovered.v, digits)} {unit}
          </strong>
          <span>{timeOf(hovered.t)}</span>
        </div>
      )}
    </figure>
  );
}
