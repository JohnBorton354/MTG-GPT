import type { Edge, Node } from "@xyflow/react";
import type { BlockNode as BlockNodeType } from "./BlockNode";
import type { HeadNodeData } from "./HeadNode";
import { formatParamCount, layerKindInfo, layerParamCount, type ArchConfig, type LayerBlock } from "../types";

const HEAD_Y_START = 220; // below the main layer-box row (which sits at y=60)
const HEAD_Y_STEP = 42;
const HEAD_X_STEP = 40; // heads within one layer fan out horizontally around the layer's own x

export function layerSizeDetail(layer: LayerBlock): string {
  switch (layer.kind) {
    case "attention":
      return layer.nKvHead && layer.nKvHead !== layer.nHead
        ? `${layer.nHead} heads (${layer.nKvHead} kv)`
        : `${layer.nHead} heads`;
    case "local_attention":
      return `${layer.nHead} heads, window ${layer.windowSize}`;
    case "mlp":
      return `${layer.hiddenMult}x hidden`;
    case "gated_mlp":
      return `${layer.hiddenMult}x hidden (gated)`;
    case "conv1d":
      return layer.depthwise ? `kernel ${layer.kernelSize} (depthwise)` : `kernel ${layer.kernelSize}`;
    case "norm":
      return layer.variant === "rms" ? "RMSNorm" : "LayerNorm";
  }
}

/** Normalizes raw per-layer activation magnitudes to a 0-1 range (min-max across the current
 * snapshot) so BlockNode can tint every node on a shared, comparable scale - the raw values'
 * absolute magnitude varies a lot architecture to architecture, but "which layers are hottest
 * right now, relative to each other" is comparable across any architecture. */
function normalizeIntensities(layerStats: number[]): number[] {
  const lo = Math.min(...layerStats);
  const hi = Math.max(...layerStats);
  const range = hi - lo;
  return layerStats.map((v) => (range > 1e-9 ? (v - lo) / range : 0.5));
}

function isAttentionLayer(layer: LayerBlock): layer is Extract<LayerBlock, { kind: "attention" | "local_attention" }> {
  return layer.kind === "attention" || layer.kind === "local_attention";
}

const HEADS_PER_ROW = 5;

/** Head-node ids for one attention layer, "<layerId>-h0", "<layerId>-h1", ... - the only place
 * this id shape is defined, shared by the node-building and edge-building passes below. */
function headIds(layer: LayerBlock): string[] {
  if (!isAttentionLayer(layer)) return [];
  return Array.from({ length: layer.nHead }, (_, h) => `${layer.id}-h${h}`);
}

/** The HeadNode row/col grid position for head index h within its layer's column, centered
 * under the layer's own x so the fan-out reads as "belonging to" that layer above it. */
function headPosition(layerX: number, h: number): { x: number; y: number } {
  const row = Math.floor(h / HEADS_PER_ROW);
  const col = h % HEADS_PER_ROW;
  const rowCount = Math.min(HEADS_PER_ROW, 1 + h - row * HEADS_PER_ROW);
  const rowWidth = (rowCount - 1) * HEAD_X_STEP;
  return { x: layerX - rowWidth / 2 + col * HEAD_X_STEP, y: HEAD_Y_START + row * HEAD_Y_STEP };
}

/** A diagram node per layer in sequence, so a heterogeneous stack is visibly heterogeneous
 * rather than collapsed into one "Block x N" node. Shared between the Build Model tab (static
 * architecture preview) and the Training tab (same diagram, live-tinted by layerStats) - see
 * BlockNode's `intensity` field and train_service.py's _read_layer_stats for where that data
 * comes from. layerStats, when given, must be in cfg.layers order position-for-position - that
 * positional correspondence is the only thing that correlates a frontend node (keyed by a
 * frontend-only id) to a backend layer (the backend has no concept of that id at all).
 *
 * Every attention/local_attention layer additionally gets one small HeadNode per head, fanned
 * out below its BlockNode, plus a dense edge between every head of one attention layer and
 * every head of the NEXT attention layer directly adjacent to it in the stack - a transformer
 * doesn't actually wire head N of one layer to head N of the next (every head reads the full
 * mixed residual stream from the previous layer, not a specific head's output), so a complete
 * bipartite fan between adjacent attention layers' heads is the honest picture, not a sparser
 * one-to-one correspondence. A non-attention layer in between breaks that chain - its own
 * BlockNode-to-BlockNode edge already carries the "information flows through here" meaning. */
export function archDiagram(
  cfg: ArchConfig,
  layerStats?: number[] | null
): { nodes: (BlockNodeType | Node<HeadNodeData>)[]; edges: Edge[] } {
  const intensities = layerStats && layerStats.length === cfg.layers.length ? normalizeIntensities(layerStats) : null;
  const layerX = (i: number) => 280 + i * 220;

  const blockNodes: BlockNodeType[] = [
    {
      id: "embed",
      type: "block",
      position: { x: 0, y: 60 },
      data: { label: "Token + Positional Embedding", kind: "embedding", detail: `vocab ${cfg.vocabSize} x d${cfg.nEmbd}` },
    },
    ...cfg.layers.map((layer, i) => {
      const info = layerKindInfo(layer.kind);
      const sizeDetail = layerSizeDetail(layer);
      return {
        id: layer.id,
        type: "block",
        position: { x: layerX(i), y: 60 },
        data: {
          label: `${info.label} #${i + 1}`,
          kind: layer.kind,
          detail: `${sizeDetail} · ~${formatParamCount(layerParamCount(layer, cfg.nEmbd))}`,
          intensity: intensities?.[i],
        },
      };
    }),
    {
      id: "head",
      type: "block",
      position: { x: layerX(cfg.layers.length), y: 60 },
      data: { label: "LM Head (tied embedding)", kind: "head" },
    },
  ];

  const headNodes: Node<HeadNodeData>[] = cfg.layers.flatMap((layer, i) => {
    if (!isAttentionLayer(layer)) return [];
    const color = layerKindInfo(layer.kind).color;
    const sharesKv = layer.nKvHead != null && layer.nKvHead !== layer.nHead;
    return headIds(layer).map((id, h) => ({
      id,
      type: "headUnit",
      position: headPosition(layerX(i), h),
      data: { label: `H${h + 1}`, color, sharesKv },
    }));
  });

  const chain = ["embed", ...cfg.layers.map((l) => l.id), "head"];
  const edges: Edge[] = chain.slice(0, -1).map((source, i) => ({ id: `e${i}`, source, target: chain[i + 1] }));

  cfg.layers.forEach((layer, i) => {
    const ids = headIds(layer);
    // "contains" edges from the layer's own box down to each of its heads.
    ids.forEach((headId) =>
      edges.push({ id: `contains-${headId}`, source: layer.id, target: headId, style: { opacity: 0.35 }, animated: false })
    );
    // Dense fan to the next layer's heads, only when that next layer is also attention-kind.
    const next = cfg.layers[i + 1];
    if (next && isAttentionLayer(next)) {
      const nextIds = headIds(next);
      for (const from of ids) {
        for (const to of nextIds) {
          edges.push({ id: `hh-${from}-${to}`, source: from, target: to, style: { opacity: 0.15 }, animated: false });
        }
      }
    }
  });

  return { nodes: [...blockNodes, ...headNodes], edges };
}
