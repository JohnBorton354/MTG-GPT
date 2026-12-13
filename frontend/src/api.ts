const BASE_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${BASE_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new ApiError(0, `Could not reach the API at ${BASE_URL}. Is uvicorn running?`);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, body.detail ?? res.statusText);
  }
  return res.json();
}

export interface ClassifyResult {
  route: string;
  scores: Record<string, number>;
  hints: Record<string, unknown>;
}

export function classifyQuery(query: string): Promise<ClassifyResult> {
  return request("/api/classify", { method: "POST", body: JSON.stringify({ query }) });
}

export interface CardSearchResult {
  exact: Record<string, unknown> | null;
  results: Record<string, unknown>[];
}

export function searchCards(q: string, format?: string): Promise<CardSearchResult> {
  const params = new URLSearchParams({ q });
  if (format) params.set("format", format);
  return request(`/api/cards/search?${params}`);
}

export interface RuleSearchResult {
  hints: Record<string, unknown>;
  results: Record<string, unknown>[];
}

export function searchRules(q: string): Promise<RuleSearchResult> {
  return request(`/api/rules/search?${new URLSearchParams({ q })}`);
}

export interface TrainStartConfig {
  layers: Record<string, unknown>[]; // backend layer-spec dicts - see models/gpt.py's GPTConfig docstring
  n_embd: number;
  block_size: number;
  source: "mtg-rules" | "mtg-cards" | "both";
  sample_size: number;
  batch_size: number;
  val_split: number;
  epochs: number;
  purpose?: string | null;
  tier?: string | null; // display label only (e.g. "nano") - never a structural lookup backend-side
  // Advanced, optional overrides for the backend's TrainConfig defaults - omitted means "use
  // the backend's own default."
  lr?: number;
  warmup_steps?: number;
  weight_decay?: number;
  grad_clip?: number;
}

export interface TrainStatus {
  status: "running" | "completed" | "stopped" | "error" | string;
  points: {
    step: number; loss: number; valLoss: number | null;
    lr?: number; gradNorm?: number; tokensPerSec?: number;
  }[];
  samples: { step: number; text: string }[];
  layer_stats?: number[] | null;
  error?: string | null;
}

export function startTraining(cfg: TrainStartConfig): Promise<{ run_id: string }> {
  return request("/api/train/start", { method: "POST", body: JSON.stringify(cfg) });
}

export function getTrainingStatus(runId: string): Promise<TrainStatus> {
  return request(`/api/train/${runId}`);
}

export function stopTraining(runId: string): Promise<{ stopped: boolean }> {
  return request(`/api/train/${runId}/stop`, { method: "POST" });
}
