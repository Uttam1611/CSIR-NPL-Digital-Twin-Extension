export const FAULT_LABEL: Record<string, string> = {
  Normal: "Healthy",
  Ball: "Ball defect",
  InnerRace: "Inner-race defect",
  OuterRace: "Outer-race defect",
};

export function fmt(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined || Number.isNaN(v) ? "–" : v.toFixed(digits);
}

export function pct(v: number | null | undefined): string {
  return v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`;
}

export function timeOf(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export type Severity = "good" | "warning" | "critical" | "unknown";

export function severityOf(fault: string | null | undefined, confidence?: number | null): Severity {
  if (!fault) return "unknown";
  if (fault === "Normal") return "good";
  return (confidence ?? 0) >= 0.75 ? "critical" : "warning";
}
