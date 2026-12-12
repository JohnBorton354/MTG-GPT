export type Purpose =
  | "card_info"
  | "rules_lookup"
  | "card_rulings"
  | "game_state"
  | "deck_building";

export interface PurposeInfo {
  id: Purpose;
  label: string;
  kind: "algorithm" | "self_trained";
  color: string; // CSS var() reference, fixed per purpose (categorical identity)
  description: string;
}

// No hosted LLM anywhere: "algorithm" purposes are pure retrieval (no model at all);
// "self_trained" purposes are answered by a from-scratch-trained local model once one
// exists in the registry, never a hosted API, not even as a fallback.
export const PURPOSES: PurposeInfo[] = [
  {
    id: "card_info",
    label: "Card info & legality",
    kind: "algorithm",
    color: "var(--series-blue)",
    description: "Exact/fuzzy card lookup plus legal/banned/restricted status per format.",
  },
  {
    id: "rules_lookup",
    label: "Official rule lookup",
    kind: "algorithm",
    color: "var(--series-aqua)",
    description: "Hybrid BM25 + kNN retrieval over the Comprehensive Rules and glossary.",
  },
  {
    id: "card_rulings",
    label: "Card rulings lookup",
    kind: "algorithm",
    color: "var(--series-yellow)",
    description: "Returns official rulings text attached to a specific card.",
  },
  {
    id: "game_state",
    label: "Game state / ruling Q&A",
    kind: "self_trained",
    color: "var(--series-green)",
    description: "Self-trained local model reasoning over multiple retrieved rules + cards for interaction questions.",
  },
  {
    id: "deck_building",
    label: "Deck-building advice",
    kind: "self_trained",
    color: "var(--series-violet)",
    description: "Commander-only for now; strategic suggestions from a self-trained local model, scoped by hard legality checks first.",
  },
];

export function purposeInfo(id: Purpose): PurposeInfo {
  return PURPOSES.find((p) => p.id === id) ?? PURPOSES[0];
}

// The only purposes that ever need a trained model (the other 3 are pure-retrieval algorithms).
export const MODEL_PURPOSES: Purpose[] = PURPOSES.filter((p) => p.kind === "self_trained").map((p) => p.id);

// ---------- Model builder: transformer architecture design ----------
//
// A model here is a decoder-only transformer (nanoGPT-style), sized to land in the project's
// 1M-50M parameter budget, assembled from a user-ordered sequence of heterogeneous layer blocks
// rather than one homogeneous repeated block - each layer picks its own kind (attention/mlp/
// conv1d/norm) and size. nEmbd/blockSize/vocabSize stay global settings since the residual-stream
// width really is shared across a real transformer's layers.

export type LayerKind = "attention" | "mlp" | "conv1d" | "norm";

export interface LayerKindInfo {
  id: LayerKind;
  label: string; // "Self-attention"
  shortLabel: string; // "Attn" - diagram/row label
  color: string; // var(--series-*), distinct per kind
  description: string; // pedagogical one-liner, surfaced in the builder UI
}

export const LAYER_KINDS: LayerKindInfo[] = [
  {
    id: "attention",
    label: "Self-attention",
    shortLabel: "Attn",
    color: "var(--series-aqua)",
    description: "Global token-mixing — every position can attend to every other position in the context window.",
  },
  {
    id: "mlp",
    label: "Feed-forward (MLP)",
    shortLabel: "MLP",
    color: "var(--series-yellow)",
    description: "Per-token nonlinear transform — no mixing across positions, just a wider-then-narrower projection on each token independently.",
  },
  {
    id: "conv1d",
    label: "1D convolution",
    shortLabel: "Conv",
    color: "var(--series-orange)",
    description: "Local, fixed-window token mixing (like an n-gram filter) — cheaper receptive field than attention, but can't see past its kernel width.",
  },
  {
    id: "norm",
    label: "Normalization",
    shortLabel: "Norm",
    color: "var(--series-magenta)",
    description: "Rescales activations to stabilize training — negligible parameter cost, no mixing or nonlinearity of its own.",
  },
];

export function layerKindInfo(id: LayerKind): LayerKindInfo {
  return LAYER_KINDS.find((k) => k.id === id) ?? LAYER_KINDS[0];
}

export interface LayerBase {
  id: string;
}
export interface AttentionLayer extends LayerBase {
  kind: "attention";
  nHead: number;
}
export interface MlpLayer extends LayerBase {
  kind: "mlp";
  hiddenMult: number; // feed-forward expansion ratio
}
export interface Conv1dLayer extends LayerBase {
  kind: "conv1d";
  kernelSize: number;
}
export interface NormLayer extends LayerBase {
  kind: "norm";
}
export type LayerBlock = AttentionLayer | MlpLayer | Conv1dLayer | NormLayer;

export function defaultLayer(kind: LayerKind): LayerBlock {
  const id = crypto.randomUUID();
  switch (kind) {
    case "attention":
      return { id, kind, nHead: 4 };
    case "mlp":
      return { id, kind, hiddenMult: 4 };
    case "conv1d":
      return { id, kind, kernelSize: 3 };
    case "norm":
      return { id, kind };
  }
}

export type PresetId =
  | "nano"
  | "small"
  | "medium"
  | "large"
  | "conv-attn-hybrid"
  | "attention-heavy"
  | "deep-narrow"
  | "shallow-wide";
export type ArchTier = PresetId | "custom";

export interface ArchConfig {
  tier: ArchTier;
  layers: LayerBlock[];
  nEmbd: number;
  blockSize: number;
  vocabSize: number;
}

// Preset blueprints are typed separately from LayerBlock (not Omit<LayerBlock, "id">[]) because
// Omit doesn't distribute over a discriminated union - it would collapse to only the fields
// common to every variant (id, kind) and silently drop nHead/hiddenMult/kernelSize.
type LayerSpec =
  | { kind: "attention"; nHead: number }
  | { kind: "mlp"; hiddenMult: number }
  | { kind: "conv1d"; kernelSize: number }
  | { kind: "norm" };

function withIds(spec: LayerSpec[]): LayerBlock[] {
  return spec.map((s) => ({ ...s, id: crypto.randomUUID() })) as LayerBlock[];
}
function repeat(spec: LayerSpec[], times: number): LayerSpec[] {
  return Array.from({ length: times }, () => spec).flat();
}

interface ArchPresetDef {
  label: string;
  description: string;
  nEmbd: number;
  blockSize: number;
  vocabSize: number;
  layerSpec: LayerSpec[];
}

export const ARCH_PRESETS: Record<PresetId, ArchPresetDef> = {
  nano: {
    label: "nano",
    description: "4x [attention, MLP] — smallest baseline, ~1.3M params.",
    nEmbd: 128,
    blockSize: 256,
    vocabSize: 4096,
    layerSpec: repeat([{ kind: "attention", nHead: 4 }, { kind: "mlp", hiddenMult: 4 }], 4),
  },
  small: {
    label: "small",
    description: "6x [attention, MLP], wider — ~6.9M params.",
    nEmbd: 256,
    blockSize: 256,
    vocabSize: 8192,
    layerSpec: repeat([{ kind: "attention", nHead: 8 }, { kind: "mlp", hiddenMult: 4 }], 6),
  },
  medium: {
    label: "medium",
    description: "8x [attention, MLP], wider still — ~17.4M params.",
    nEmbd: 384,
    blockSize: 384,
    vocabSize: 8192,
    layerSpec: repeat([{ kind: "attention", nHead: 8 }, { kind: "mlp", hiddenMult: 4 }], 8),
  },
  large: {
    label: "large",
    description: "12x [attention, MLP], widest baseline — ~42.1M params.",
    nEmbd: 512,
    blockSize: 384,
    vocabSize: 8192,
    layerSpec: repeat([{ kind: "attention", nHead: 8 }, { kind: "mlp", hiddenMult: 4 }], 12),
  },
  "conv-attn-hybrid": {
    label: "Conv-Attention Hybrid",
    description: "4x [conv1d, attention, mlp] — local vs. global mixing at the same width, ~5.5M params.",
    nEmbd: 240,
    blockSize: 256,
    vocabSize: 6144,
    layerSpec: repeat(
      [{ kind: "conv1d", kernelSize: 5 }, { kind: "attention", nHead: 6 }, { kind: "mlp", hiddenMult: 4 }],
      4
    ),
  },
  "attention-heavy": {
    label: "Attention-Heavy",
    description: "2 attention layers per 1 MLP layer — ~7.4M params.",
    nEmbd: 256,
    blockSize: 256,
    vocabSize: 8192,
    layerSpec: repeat(
      [{ kind: "attention", nHead: 8 }, { kind: "attention", nHead: 8 }, { kind: "mlp", hiddenMult: 4 }],
      5
    ),
  },
  "deep-narrow": {
    label: "Deep & Narrow",
    description: "24 layers at d192 — many thin layers, ~6.5M params.",
    nEmbd: 192,
    blockSize: 256,
    vocabSize: 6144,
    layerSpec: repeat([{ kind: "attention", nHead: 6 }, { kind: "mlp", hiddenMult: 4 }], 12),
  },
  "shallow-wide": {
    label: "Shallow & Wide",
    description: "6 layers at d384 — few wide layers, a comparable budget to Deep & Narrow (~7.8M params).",
    nEmbd: 384,
    blockSize: 256,
    vocabSize: 6144,
    layerSpec: repeat([{ kind: "attention", nHead: 8 }, { kind: "mlp", hiddenMult: 4 }], 3),
  },
};

// The only tiers with a matching backend architecture (mtg_rag/models/sizing.py's PRESETS is
// a uniform n_layer/n_head/n_embd repeated-block GPT); the other 4 named presets and any
// "custom" architecture are heterogeneous per-layer designs with no backend equivalent, so
// they stay on the simulated curve until the backend grows one.
export const REAL_TRAINING_TIERS: ReadonlySet<ArchTier> = new Set(["nano", "small", "medium", "large"]);

export function defaultArchConfig(id: PresetId = "nano"): ArchConfig {
  const p = ARCH_PRESETS[id];
  return { tier: id, nEmbd: p.nEmbd, blockSize: p.blockSize, vocabSize: p.vocabSize, layers: withIds(p.layerSpec) };
}

/** Per-layer parameter contribution. Attention/MLP/Conv formulas are all O(d^2) so that a
 * local-vs-global mixing tradeoff (conv1d vs attention) is comparable at a given param budget. */
export function layerParamCount(layer: LayerBlock, nEmbd: number): number {
  switch (layer.kind) {
    case "attention":
      // QKV (3*d^2) + output projection (d^2) = 4d^2. n_head only changes how d is split across
      // heads (head_dim = d/n_head) - it doesn't change the param count.
      return 4 * nEmbd * nEmbd;
    case "mlp":
      // up-projection (d -> ratio*d) + down-projection (ratio*d -> d) = 2*ratio*d^2.
      return 2 * layer.hiddenMult * nEmbd * nEmbd;
    case "conv1d":
      // Full-channel 1D conv: each of the d output channels learns a (kernel_size x d) filter
      // over every input channel, so params = kernel_size*d^2. A depthwise conv (kernel_size*d,
      // no cross-channel mixing) would be far cheaper but qualitatively different - not modeled.
      return layer.kernelSize * nEmbd * nEmbd;
    case "norm":
      // LayerNorm: one learned scale + one learned bias per channel.
      return 2 * nEmbd;
  }
}

/** vocab/positional embeddings (tied lm_head, so the embedding table is the only output cost)
 * + the sum of each layer's own param count. */
export function estimateParamCount(cfg: ArchConfig): number {
  const fixed = cfg.vocabSize * cfg.nEmbd + cfg.blockSize * cfg.nEmbd;
  return fixed + cfg.layers.reduce((sum, l) => sum + layerParamCount(l, cfg.nEmbd), 0);
}

export function archValidationError(cfg: ArchConfig): string | null {
  const bad = cfg.layers.find(
    (l): l is AttentionLayer => l.kind === "attention" && cfg.nEmbd % l.nHead !== 0
  );
  if (bad) return `An attention layer's head count (${bad.nHead}) must divide the embedding dim (${cfg.nEmbd}).`;
  if (cfg.layers.length === 0) return "Add at least one layer.";
  return null;
}

export function describeLayers(layers: LayerBlock[]): string {
  const counts = new Map<LayerKind, number>();
  for (const l of layers) counts.set(l.kind, (counts.get(l.kind) ?? 0) + 1);
  const parts = LAYER_KINDS.filter((k) => counts.get(k.id)).map((k) => `${counts.get(k.id)} ${k.shortLabel.toLowerCase()}`);
  return `${layers.length} layers (${parts.join(", ")})`;
}

export function formatParamCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export interface ModelDef {
  id: string;
  name: string;
  purpose: Purpose; // restricted to MODEL_PURPOSES in the Builder UI
  status: "untrained" | "training" | "trained";
  createdAt: number;
  arch: ArchConfig;
  paramCount: number; // estimateParamCount(arch), cached at save time
}

// ---------- Training ----------

export interface TrainingConfig {
  modelId: string;
  sourceIndex: "mtg-rules" | "mtg-cards" | "both";
  sampleSize: number;
  batchSize: number;
  valSplit: number;
  epochs: number;
  liveVisualization: boolean;
}

export interface TrainingPoint {
  step: number;
  loss: number;
  // null before the backend's first eval_interval checkpoint - see train_service.py's
  // _read_points, which forward-fills val_loss onto later points but has nothing to fill
  // earlier ones with yet.
  valLoss: number | null;
}

/** One trained attempt at a model, under one training config. A model can accumulate many
 * versions (same architecture, different training strategies) so Compare can show how the
 * strategy - not just the architecture - affects performance.
 *
 * backend records which loss curve this version actually has: "real" means it came from
 * mtg_rag/train.py's PyTorch pretraining loop via /api/train (only nano/small/medium/large
 * tiers have a matching backend architecture - see train_service.py's PRESETS check);
 * "simulated" is the synthetic curve in training/simulate.ts, used for custom/hybrid
 * architectures and as a fallback when the backend is unreachable. */
export interface TrainingVersion {
  id: string;
  modelId: string;
  label: string; // "v1", "v2", ... sequential per model
  config: TrainingConfig;
  status: "running" | "done" | "stopped" | "error";
  points: TrainingPoint[];
  startedAt: number;
  finishedAt?: number;
  backend?: "real" | "simulated";
  runId?: string; // mtg_rag registry run id (e.g. "gen-pretrain-20261212-091500-123456"), real runs only
  error?: string;
}

// ---------- Data sources: what feeds what ----------
//
// Shared between the Training tab (what data a run actually samples from) and the Data tab
// (what each index is used for) so the explanation only has to be written once.

export interface DataSourceInfo {
  id: TrainingConfig["sourceIndex"];
  label: string;
  plainEnglish: string;
  usedByAlgorithms: Purpose[]; // pure-retrieval purposes querying this index directly today
  usedForTraining: Purpose[]; // self-trained purposes whose training sample is drawn from this index
}

export const DATA_SOURCES: DataSourceInfo[] = [
  {
    id: "mtg-rules",
    label: "mtg-rules index",
    plainEnglish:
      "Comprehensive Rules sections and glossary entries (e.g. rule 702.19b on trample) — official rules text, not card text.",
    usedByAlgorithms: ["rules_lookup"],
    usedForTraining: ["game_state"],
  },
  {
    id: "mtg-cards",
    label: "mtg-cards index",
    plainEnglish: "Oracle card text (name, cost, type, rules text) plus each card's official rulings.",
    usedByAlgorithms: ["card_info", "card_rulings"],
    usedForTraining: ["deck_building"],
  },
  {
    id: "both",
    label: "mtg-rules + mtg-cards",
    plainEnglish: "Both indices combined — rules text and card text together.",
    usedByAlgorithms: ["rules_lookup", "card_info", "card_rulings"],
    usedForTraining: ["game_state", "deck_building"],
  },
];

export function dataSourceInfo(id: TrainingConfig["sourceIndex"]): DataSourceInfo {
  return DATA_SOURCES.find((d) => d.id === id) ?? DATA_SOURCES[0];
}

// ---------- Chat ----------

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  topic: string;
  modelId: string | null;
  createdAt: number;
}

// ---------- Benchmarks / Compare ----------

export interface BenchmarkItem {
  id: string;
  prompt: string;
  expected: string;
  category: string;
}

export interface BenchmarkResult {
  modelId: string;
  purpose: Purpose;
  score: number; // 0..1 accuracy against the seed benchmark
  n: number;
}
