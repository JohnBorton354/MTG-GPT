import type {
  CardBrowseParams,
  CardBrowseResult,
  DataPoolInfo,
  DataPoolPageResult,
  DataPoolSampleResult,
  GlossaryResult,
  RetrieveExplainResult,
  RulesSectionResult,
  RulesTreeResult,
} from "./data/catalogTypes";
import type {
  CardGenAttrs,
  CypherResult,
  GeneratedCard,
  GraphSnapshot,
  RunSummary,
  SftStartConfig,
  SftStatus,
} from "./types";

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

export function explainRetrieval(q: string, scope: "all" | "rules" | "cards" = "all"): Promise<RetrieveExplainResult> {
  return request(`/api/retrieve/explain?${new URLSearchParams({ q, scope })}`);
}

export function browseCards(params: CardBrowseParams): Promise<CardBrowseResult> {
  const sp = new URLSearchParams();
  if (params.q) sp.set("q", params.q);
  sp.set("sort", params.sort ?? "name_asc");
  sp.set("page", String(params.page ?? 1));
  sp.set("page_size", String(params.page_size ?? 24));
  for (const [name, values] of Object.entries(params.include ?? {})) {
    for (const v of values ?? []) sp.append(name, v);
  }
  for (const [name, values] of Object.entries(params.exclude ?? {})) {
    for (const v of values ?? []) sp.append(`exclude_${name}`, v);
  }
  for (const v of params.nameContains ?? []) sp.append("name_contains", v);
  for (const v of params.nameExcludes ?? []) sp.append("name_excludes", v);
  for (const v of params.textContains ?? []) sp.append("text_contains", v);
  for (const v of params.textExcludes ?? []) sp.append("text_excludes", v);
  return request(`/api/cards/browse?${sp}`);
}

export function getRulesTree(): Promise<RulesTreeResult> {
  return request("/api/rules/tree");
}

export function getRulesSection(sectionId: string): Promise<RulesSectionResult> {
  return request(`/api/rules/section/${encodeURIComponent(sectionId)}`);
}

export function getGlossary(): Promise<GlossaryResult> {
  return request("/api/rules/glossary");
}

export function listDataPools(): Promise<{ pools: DataPoolInfo[] }> {
  return request("/api/datapools");
}

export function sampleDataPool(poolId: string, n = 20, seed?: number): Promise<DataPoolSampleResult> {
  const sp = new URLSearchParams({ n: String(n) });
  if (seed != null) sp.set("seed", String(seed));
  return request(`/api/datapools/${encodeURIComponent(poolId)}/sample?${sp}`);
}

export function pageDataPool(poolId: string, offset: number, limit: number): Promise<DataPoolPageResult> {
  const sp = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  return request(`/api/datapools/${encodeURIComponent(poolId)}/page?${sp}`);
}

export function listRuns(kind?: string, purpose?: string): Promise<{ runs: RunSummary[] }> {
  const sp = new URLSearchParams();
  if (kind) sp.set("kind", kind);
  if (purpose) sp.set("purpose", purpose);
  return request(`/api/runs?${sp}`);
}

export function startSft(cfg: SftStartConfig): Promise<{ run_id: string }> {
  return request("/api/sft/start", { method: "POST", body: JSON.stringify(cfg) });
}

export function getSftStatus(runId: string): Promise<SftStatus> {
  return request(`/api/sft/${runId}`);
}

export function stopSft(runId: string): Promise<{ stopped: boolean }> {
  return request(`/api/sft/${runId}/stop`, { method: "POST" });
}

export function generateCard(runId: string, attrs: CardGenAttrs): Promise<GeneratedCard> {
  return request("/api/generate/card", { method: "POST", body: JSON.stringify({ run_id: runId, ...attrs }) });
}

export type GraphName = "rules" | "cards" | "combined";

export function getGraphOverview(graph: GraphName): Promise<GraphSnapshot> {
  return request(`/api/graph/overview?${new URLSearchParams({ graph })}`);
}

export function getGraphNeighbors(graph: GraphName, nodeId: number, label?: string): Promise<GraphSnapshot> {
  const sp = new URLSearchParams({ graph, node_id: String(nodeId) });
  if (label) sp.set("label", label);
  return request(`/api/graph/neighbors?${sp}`);
}

export function getGraphCenter(graph: GraphName, nodeId: number, hops: number, label?: string): Promise<GraphSnapshot> {
  const sp = new URLSearchParams({ graph, node_id: String(nodeId), hops: String(hops) });
  if (label) sp.set("label", label);
  return request(`/api/graph/center?${sp}`);
}

export interface GraphDegree {
  direct: number;
  within_2_hops: number;
}

export function getGraphDegree(graph: GraphName, nodeId: number): Promise<GraphDegree> {
  return request(`/api/graph/degree?${new URLSearchParams({ graph, node_id: String(nodeId) })}`);
}

export function runCypher(graph: GraphName, query: string): Promise<CypherResult> {
  return request("/api/graph/cypher", { method: "POST", body: JSON.stringify({ graph, query }) });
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

export function pauseTraining(runId: string): Promise<{ paused: boolean }> {
  return request(`/api/train/${runId}/pause`, { method: "POST" });
}

export function resumeTraining(runId: string): Promise<{ run_id: string }> {
  return request(`/api/train/${runId}/resume`, { method: "POST" });
}

// ---------- LoRA (game_state/deck_building on a public pretrained base) ----------

export interface BaseModelEntry {
  id: string;
  hf_id: string;
}

export function listBaseModels(): Promise<{ base_models: BaseModelEntry[] }> {
  return request("/api/lora/base-models");
}

export function getSymbology(): Promise<{ symbols: string[] }> {
  return request("/api/symbology");
}

export interface LoraStartConfig {
  purpose: string;
  base_model_id: string;
  mode?: "pretrain" | "sft";
  source?: "mtg-rules" | "mtg-cards" | "both";
  sample_size?: number | null;
  val_split?: number;
  max_steps: number;
  device?: string;
  r?: number;
  alpha?: number;
  dropout?: number;
  jsonl_path?: string | null;
  checkpoint_every?: number | null;
  keep_last_checkpoints?: number | null;
  lr?: number;
  warmup_steps?: number;
  grad_clip?: number;
}

export interface LoraStatus {
  status: "running" | "paused" | "completed" | "stopped" | "error" | string;
  points: { step: number; loss: number; valLoss: number | null; lr?: number; gradNorm?: number }[];
  base_model_id?: string | null;
  mode?: string | null;
  error?: string | null;
}

export function startLora(cfg: LoraStartConfig): Promise<{ run_id: string }> {
  return request("/api/lora/start", { method: "POST", body: JSON.stringify(cfg) });
}

export function getLoraStatus(runId: string): Promise<LoraStatus> {
  return request(`/api/lora/${runId}`);
}

export function stopLora(runId: string): Promise<{ stopped: boolean }> {
  return request(`/api/lora/${runId}/stop`, { method: "POST" });
}

export function pauseLora(runId: string): Promise<{ paused: boolean }> {
  return request(`/api/lora/${runId}/pause`, { method: "POST" });
}

export function resumeLora(runId: string): Promise<{ run_id: string }> {
  return request(`/api/lora/${runId}/resume`, { method: "POST" });
}

export function generateLora(runId: string, prompt: string, maxNewTokens = 200): Promise<{ text: string }> {
  return request("/api/lora/generate", {
    method: "POST",
    body: JSON.stringify({ run_id: runId, prompt, max_new_tokens: maxNewTokens }),
  });
}
