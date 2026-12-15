export type Purpose =
  | "card_info"
  | "rules_lookup"
  | "card_rulings"
  | "game_state"
  | "deck_building"
  | "card_generation";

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
  {
    id: "card_generation",
    label: "Card generation",
    kind: "self_trained",
    color: "var(--series-red)",
    description: "Generates a full custom card (name + oracle text, no imagery) from chosen attributes — a self-trained model fine-tuned (SFT) on the existing card corpus, not a retrieval algorithm.",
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

export type LayerKind = "attention" | "local_attention" | "mlp" | "gated_mlp" | "conv1d" | "norm";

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
    description: "Global token-mixing — every position can attend to every other position in the context window. The reliable default; pair with MLP for the standard transformer block.",
  },
  {
    id: "local_attention",
    label: "Local (windowed) attention",
    shortLabel: "LocalAttn",
    color: "var(--series-green)",
    description: "Same mechanism as self-attention, but each position only attends to a fixed window of recent positions — cheaper than global attention, good mixed with occasional full attention for long-range reasoning at lower average cost.",
  },
  {
    id: "mlp",
    label: "Feed-forward (MLP)",
    shortLabel: "MLP",
    color: "var(--series-yellow)",
    description: "Per-token nonlinear transform — no mixing across positions, just a wider-then-narrower projection on each token independently.",
  },
  {
    id: "gated_mlp",
    label: "Gated MLP (SwiGLU)",
    shortLabel: "GatedMLP",
    color: "var(--series-red)",
    description: "A gated feed-forward (two up-projections — a gate and a value — multiplied together before projecting back down): more expressive than plain MLP at the same hidden_mult, at 50% more params (3x·d² vs 2x·d²) — this builder defaults its hidden_mult lower (3 vs MLP's 4) to keep a straight swap roughly param-neutral.",
  },
  {
    id: "conv1d",
    label: "1D convolution",
    shortLabel: "Conv",
    color: "var(--series-orange)",
    description: "Local, fixed-window token mixing (like an n-gram filter) — cheaper receptive field than attention, but can't see past its kernel width. Depthwise mode cuts params further (kernel·d vs kernel·d²) but then can't mix channels at all — a strictly weaker sublayer in isolation, pick it only when that cost cut matters more than that capability.",
  },
  {
    id: "norm",
    label: "Normalization",
    shortLabel: "Norm",
    color: "var(--series-magenta)",
    description: "A bare rescaling step with no residual add of its own (unlike every other kind here) — negligible parameter cost, no mixing or nonlinearity. Most useful right after the embedding or between structurally different sub-stacks; stacking two in a row is nearly a no-op. RMSNorm variant drops mean-centering for a slightly cheaper, functionally close alternative to LayerNorm.",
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
  nKvHead?: number; // grouped-query/multi-query attention; omitted or equal to nHead = standard MHA
}
export interface LocalAttentionLayer extends LayerBase {
  kind: "local_attention";
  nHead: number;
  nKvHead?: number;
  windowSize: number; // each position attends only to the last windowSize positions (plus itself)
}
export interface MlpLayer extends LayerBase {
  kind: "mlp";
  hiddenMult: number; // feed-forward expansion ratio
}
export interface GatedMlpLayer extends LayerBase {
  kind: "gated_mlp";
  hiddenMult: number;
}
export interface Conv1dLayer extends LayerBase {
  kind: "conv1d";
  kernelSize: number;
  depthwise?: boolean; // default false (full-channel conv); true = cheaper, no cross-channel mixing
}
export interface NormLayer extends LayerBase {
  kind: "norm";
  variant?: "layer" | "rms"; // default "layer"
}
export type LayerBlock =
  | AttentionLayer
  | LocalAttentionLayer
  | MlpLayer
  | GatedMlpLayer
  | Conv1dLayer
  | NormLayer;

export function defaultLayer(kind: LayerKind): LayerBlock {
  const id = crypto.randomUUID();
  switch (kind) {
    case "attention":
      return { id, kind, nHead: 4 };
    case "local_attention":
      return { id, kind, nHead: 4, windowSize: 32 };
    case "mlp":
      return { id, kind, hiddenMult: 4 };
    case "gated_mlp":
      // Lower than mlp's default 4 so a straight mlp->gated_mlp swap (3x vs 2x the same
      // hiddenMult would be 50% more params) lands closer to param-neutral - see LAYER_KINDS'
      // description for why gated_mlp costs more per hiddenMult in the first place.
      return { id, kind, hiddenMult: 3 };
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
  | "shallow-wide"
  | "modern-mix";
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
  | { kind: "attention"; nHead: number; nKvHead?: number }
  | { kind: "local_attention"; nHead: number; nKvHead?: number; windowSize: number }
  | { kind: "mlp"; hiddenMult: number }
  | { kind: "gated_mlp"; hiddenMult: number }
  | { kind: "conv1d"; kernelSize: number; depthwise?: boolean }
  | { kind: "norm"; variant?: "layer" | "rms" };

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
  "modern-mix": {
    label: "Modern Mix",
    description:
      "RMSNorm + gated MLP + mostly-local attention with one global attention layer per block — the " +
      "combination behind most current open-weight LLMs, at this project's scale (~6.3M params).",
    nEmbd: 224,
    blockSize: 256,
    vocabSize: 6144,
    layerSpec: repeat(
      [
        { kind: "norm", variant: "rms" },
        { kind: "local_attention", nHead: 7, windowSize: 48 },
        { kind: "gated_mlp", hiddenMult: 3 },
        { kind: "attention", nHead: 7 },
        { kind: "gated_mlp", hiddenMult: 3 },
      ],
      4
    ),
  },
};

export function defaultArchConfig(id: PresetId = "nano"): ArchConfig {
  const p = ARCH_PRESETS[id];
  return { tier: id, nEmbd: p.nEmbd, blockSize: p.blockSize, vocabSize: p.vocabSize, layers: withIds(p.layerSpec) };
}

/** Per-layer parameter contribution. Attention/MLP/Conv formulas are all O(d^2) so that a
 * local-vs-global mixing tradeoff (conv1d vs attention) is comparable at a given param budget. */
export function layerParamCount(layer: LayerBlock, nEmbd: number): number {
  switch (layer.kind) {
    case "attention":
    case "local_attention": {
      // Q-proj (d^2) + out-proj (d^2), always full width; K/V-proj shrink together with the
      // kv-head share (grouped-query/multi-query attention) - collapses to the original flat
      // 4d^2 when nKvHead is omitted or equal to nHead. windowSize (local_attention only)
      // doesn't change the param count, only which positions get attended to.
      const nKvHead = layer.nKvHead ?? layer.nHead;
      return 2 * nEmbd * nEmbd + 2 * (nKvHead / layer.nHead) * nEmbd * nEmbd;
    }
    case "mlp":
      // up-projection (d -> ratio*d) + down-projection (ratio*d -> d) = 2*ratio*d^2.
      return 2 * layer.hiddenMult * nEmbd * nEmbd;
    case "gated_mlp":
      // Gate + up projections (2x) plus the down projection (1x) = 3*ratio*d^2, vs plain mlp's 2x.
      return 3 * layer.hiddenMult * nEmbd * nEmbd;
    case "conv1d":
      // Full-channel 1D conv: each of the d output channels learns a (kernel_size x d) filter
      // over every input channel, so params = kernel_size*d^2. Depthwise (one filter per
      // channel, no cross-channel mixing): kernel_size*d.
      return layer.depthwise ? layer.kernelSize * nEmbd : layer.kernelSize * nEmbd * nEmbd;
    case "norm":
      // LayerNorm: one learned scale + one learned bias per channel. RMSNorm: scale only, no
      // mean-centering/shift term, so half the (already tiny) param cost.
      return layer.variant === "rms" ? nEmbd : 2 * nEmbd;
  }
}

/** vocab/positional embeddings (tied lm_head, so the embedding table is the only output cost)
 * + the sum of each layer's own param count. */
export function estimateParamCount(cfg: ArchConfig): number {
  const fixed = cfg.vocabSize * cfg.nEmbd + cfg.blockSize * cfg.nEmbd;
  return fixed + cfg.layers.reduce((sum, l) => sum + layerParamCount(l, cfg.nEmbd), 0);
}

export function archValidationError(cfg: ArchConfig): string | null {
  const attnLayers = cfg.layers.filter(
    (l): l is AttentionLayer | LocalAttentionLayer => l.kind === "attention" || l.kind === "local_attention"
  );
  const badHead = attnLayers.find((l) => cfg.nEmbd % l.nHead !== 0);
  if (badHead) return `An attention layer's head count (${badHead.nHead}) must divide the embedding dim (${cfg.nEmbd}).`;
  const badKvHead = attnLayers.find((l) => l.nKvHead != null && l.nHead % l.nKvHead !== 0);
  if (badKvHead) {
    return `An attention layer's head count (${badKvHead.nHead}) must divide its n_kv_head (${badKvHead.nKvHead}).`;
  }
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

export type ModelStatus = "untrained" | "training" | "paused" | "trained";

// ---------- LoRA: a public pretrained base + a trained adapter, instead of a from-scratch arch ----------
//
// game_state/deck_building only (see lora_train.LORA_PURPOSES on the backend) - card_generation
// and the router stay from-scratch. See PLAN.md Phase 2.5 / CLAUDE.md for why.

export const LORA_PURPOSES: Purpose[] = ["game_state", "deck_building"];

export interface BaseModelInfo {
  id: string; // matches backend lora_base.BASE_MODEL_IDS key, e.g. "qwen2.5-1.5b-instruct"
  hfId: string;
  label: string;
  approxParams: string;
  license: string;
  approxVramGb: number;
}

// License text surfaced here deliberately, not glossed over - the 3B size is Qwen Research
// License (non-commercial), not Apache-2.0, even though both are "Qwen2.5-Instruct."
export const BASE_MODELS: BaseModelInfo[] = [
  {
    id: "qwen2.5-1.5b-instruct", hfId: "Qwen/Qwen2.5-1.5B-Instruct", label: "Qwen2.5 1.5B Instruct",
    approxParams: "1.5B", license: "Apache-2.0", approxVramGb: 6,
  },
  {
    id: "qwen2.5-3b-instruct", hfId: "Qwen/Qwen2.5-3B-Instruct", label: "Qwen2.5 3B Instruct",
    approxParams: "3B", license: "Qwen Research License (non-commercial)", approxVramGb: 10,
  },
];

export function baseModelInfo(id: string): BaseModelInfo | undefined {
  return BASE_MODELS.find((b) => b.id === id);
}

export interface LoraHyperparams {
  r: number;
  alpha: number;
  dropout: number;
}

export function defaultLoraHyperparams(): LoraHyperparams {
  return { r: 16, alpha: 32, dropout: 0.05 };
}

export type LoraMode = "pretrain" | "sft";

// ---------- ModelDef: a saved model is either a from-scratch architecture or a LoRA adapter ----------
//
// `kind` is optional on ScratchModelDef (not just absent) so every ModelDef object already
// persisted in a user's localStorage before this union existed - which has no `kind` field at
// all - still matches the scratch branch via `m.kind !== "lora_adapter"`, not a hard `=== "scratch"`
// check. No zustand migration needed for that reason.

export interface ScratchModelDef {
  kind?: "scratch";
  id: string;
  name: string;
  purpose: Purpose; // restricted to MODEL_PURPOSES in the Builder UI
  status: ModelStatus;
  createdAt: number;
  arch: ArchConfig;
  paramCount: number; // estimateParamCount(arch), cached at save time
}

export interface LoraAdapterModelDef {
  kind: "lora_adapter";
  id: string;
  name: string;
  purpose: Purpose; // restricted to LORA_PURPOSES in the Builder UI
  status: ModelStatus;
  createdAt: number;
  baseModelId: string; // BaseModelInfo.id
  loraConfig: LoraHyperparams;
  mode: LoraMode;
}

export type ModelDef = ScratchModelDef | LoraAdapterModelDef;

// ---------- Training ----------

export interface TrainingConfig {
  modelId: string;
  sourceIndex: "mtg-rules" | "mtg-cards" | "both";
  sampleSize: number;
  batchSize: number;
  valSplit: number;
  epochs: number;
  liveVisualization: boolean;
  // Advanced, optional - mtg_rag/train.py's TrainConfig dataclass already has all 4 of these
  // (lr=3e-4, warmupSteps=20, weightDecay=0.1, gradClip=1.0); omitting any of them here means
  // the backend just uses its own default, so these are purely an opt-in override.
  learningRate?: number;
  warmupSteps?: number;
  weightDecay?: number;
  gradClip?: number;
}

export interface TrainingPoint {
  step: number;
  loss: number;
  // null before the backend's first eval_interval checkpoint - see train_service.py's
  // _read_points, which forward-fills val_loss onto later points but has nothing to fill
  // earlier ones with yet.
  valLoss: number | null;
  // Real-run-only fields (see train_service.py's _read_points) - absent entirely for simulated
  // points, which is how the UI tells real vs. simulated apart for these without a separate flag.
  lr?: number;
  gradNorm?: number;
  tokensPerSec?: number;
}

export interface TrainingSample {
  step: number;
  text: string; // raw character-level model.generate() output - see train.generate_sample
}

// ---------- LoRA training runs: one per model, like TrainingVersion but shaped for lora_train.py ----------
//
// Kept separate from TrainingVersion rather than folding LoRA runs into that type - a LoRA run
// has no architecture/param-count/simulated-fallback concept at all (every LoRA run is real,
// there's no from-scratch model behind it to simulate), and config here is just mode/source,
// not a full ArchConfig-shaped TrainingConfig.

export interface LoraRunConfig {
  mode: LoraMode;
  source: TrainingConfig["sourceIndex"];
  sampleSize: number | null;
  valSplit: number;
  maxSteps: number;
  r: number;
  alpha: number;
  dropout: number;
  learningRate?: number;
  warmupSteps?: number;
  gradClip?: number;
}

export interface LoraRun {
  id: string;
  modelId: string;
  label: string; // "v1", "v2", ... sequential per model, same convention as TrainingVersion
  config: LoraRunConfig;
  status: "running" | "paused" | "done" | "stopped" | "error";
  points: TrainingPoint[];
  startedAt: number;
  finishedAt?: number;
  runId?: string; // mtg_rag registry run id ("gen-lora-..."), once /api/lora/start returns one
  error?: string;
}

/** One trained attempt at a model, under one training config. A model can accumulate many
 * versions (same architecture, different training strategies) so Compare can show how the
 * strategy - not just the architecture - affects performance.
 *
 * backend records which loss curve this version actually has: "real" means it came from
 * mtg_rag/train.py's PyTorch pretraining loop via /api/train - every architecture the Build
 * Model tab can construct trains for real now, there is no tier allowlist; "simulated" is the
 * synthetic curve in training/simulate.ts, used only as a fallback when the backend is
 * unreachable at the moment a run is started. */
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
  samples?: TrainingSample[]; // real runs only - see train.generate_sample
  // Latest per-layer mean-abs-activation snapshot, in cfg.layers order - real runs only, and
  // only once the first eval_interval checkpoint has happened. null, not absent, once a real
  // run exists but hasn't reached that checkpoint yet - see train_service.py's _read_layer_stats.
  layerStats?: number[] | null;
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

// ---------- Card generation (SFT fine-tuning on top of a completed pretrain run) ----------

export interface RunSummary {
  run_id: string;
  kind: "embed" | "gen-pretrain" | "gen-sft" | "gen-dpo";
  status: "running" | "completed" | "stopped" | "error";
  purpose?: string | null;
  parent_run_id?: string | null;
  tier?: string | null;
}

export interface SftStartConfig {
  parent_run_id: string;
  sample_size: number;
  batch_size: number;
  val_split: number;
  max_steps: number;
  device?: string;
}

export interface SftStatus {
  status: "running" | "completed" | "stopped" | "error" | string;
  points: { step: number; loss: number; valLoss: number | null }[];
  parent_run_id?: string | null;
  error?: string | null;
}

export interface CardGenAttrs {
  mana_cost?: string;
  type_line?: string;
  colors?: string[];
  keywords?: string[];
}

export interface GeneratedCard {
  name: string;
  oracle_text: string;
}

// ---------- Graph tab (FalkorDB) ----------

export interface GraphNode {
  id: number;
  labels: string[];
  properties: Record<string, unknown>;
}

export interface GraphEdge {
  id: number;
  type: string;
  source: number;
  target: number;
}

export interface GraphSnapshot {
  nodes: GraphNode[];
  edges: GraphEdge[];
  truncated?: boolean; // /api/graph/neighbors only - true if NEIGHBOR_LIMIT was hit
}

export interface CypherResult {
  columns: string[];
  rows: unknown[][];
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
