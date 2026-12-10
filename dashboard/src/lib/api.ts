export const API_BASE: string = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "/api";

export type FaultClass = "Normal" | "Ball" | "InnerRace" | "OuterRace";
export const FAULTS: FaultClass[] = ["Normal", "Ball", "InnerRace", "OuterRace"];

export interface UncertaintyChannel {
  channel: string;
  type_a_standard_uncertainty: number;
  type_b_standard_uncertainty: number;
  combined_standard_uncertainty: number;
  expanded_uncertainty: number;
  coverage_factor: number;
  n_samples: number;
}

export interface Prediction {
  cycle_id: string;
  fault_class: FaultClass;
  confidence: number;
  probabilities: Record<string, number>;
  model_backend: string;
  signal: { rms: number; peak: number; crest_factor: number; kurtosis: number };
  uncertainty: Record<string, UncertaintyChannel>;
  latency_ms: number;
}

export interface Telemetry {
  device_id: string;
  rpm?: number;
  current?: number;
  voltage?: number;
  frequency?: number;
  frequency_setpoint?: number;
  temperature?: number;
  vibration_rms?: number;
  running?: boolean;
  fault_class?: FaultClass | null;
  confidence?: number | null;
  uncertainty?: Record<string, UncertaintyChannel> | null;
  simulated?: boolean;
  received_at: number;
  age_s?: number;
  online?: boolean;
}

export interface Command {
  id: string;
  device_id: string;
  action: "start" | "stop" | "set_frequency" | "reset_fault";
  value: number | null;
  status: "pending" | "acked" | "failed";
  created_at: number;
  acked_at: number | null;
  detail: string | null;
}

export interface DeviceView {
  latest: Telemetry;
  history: Telemetry[];
  commands: Command[];
}

export interface SimulateResult {
  device_id: string;
  running: boolean;
  injected_fault: FaultClass;
  telemetry: Record<string, number>;
  prediction: Prediction | null;
}

export interface Health {
  status: string;
  version: string;
  model_backend: string;
  classes: string[];
  storage: string;
  uptime_s: number;
}

export interface CycleRow {
  cycle_uuid: string;
  recorded_at: string;
  rpm: number | null;
  temperature_c: number | null;
  vibration_rms_g: number | null;
  fault_class: FaultClass | null;
  confidence: number | null;
  combined_uncertainty: number | null;
}

export interface CycleSummary {
  hours: number;
  total: number;
  by_class: Record<string, number>;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/health"),
  device: (id: string) => request<DeviceView>(`/devices/${encodeURIComponent(id)}?history=90`),
  simulate: (body: { device_id: string; fault?: FaultClass; severity?: number }) =>
    request<SimulateResult>("/simulate", { method: "POST", body: JSON.stringify(body) }),
  command: (device_id: string, action: Command["action"], value?: number) =>
    request<Command>("/commands", { method: "POST", body: JSON.stringify({ device_id, action, value }) }),
  cycles: (limit = 12) => request<CycleRow[]>(`/cycles?limit=${limit}`),
  summary: (hours = 24) => request<CycleSummary>(`/cycles/summary?hours=${hours}`),
};
