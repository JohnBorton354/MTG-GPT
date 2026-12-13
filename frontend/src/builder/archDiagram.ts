import type { Edge } from "@xyflow/react";
import type { BlockNode as BlockNodeType } from "./BlockNode";
import { formatParamCount, layerKindInfo, layerParamCount, type ArchConfig, type LayerBlock } from "../types";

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

/** A diagram node per layer in sequence, so a heterogeneous stack is visibly heterogeneous
 * rather than collapsed into one "Block x N" node. Shared between the Build Model tab (static
 * architecture preview) and the Training tab (same diagram, live-tinted by layerStats) - see
 * BlockNode's `intensity` field and train_service.py's _read_layer_stats for where that data
 * comes from. layerStats, when given, must be in cfg.layers order position-for-position - that
 * positional correspondence is the only thing that correlates a frontend node (keyed by a
 * frontend-only id) to a backend layer (the backend has no concept of that id at all). */
export function archDiagram(
  cfg: ArchConfig,
  layerStats?: number[] | null
): { nodes: BlockNodeType[]; edges: Edge[] } {
  const intensities = layerStats && layerStats.length === cfg.layers.length ? normalizeIntensities(layerStats) : null;
  const nodes: BlockNodeType[] = [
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
        position: { x: 280 + i * 220, y: 60 },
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
      position: { x: 280 + cfg.layers.length * 220, y: 60 },
      data: { label: "LM Head (tied embedding)", kind: "head" },
    },
  ];
  const chain = ["embed", ...cfg.layers.map((l) => l.id), "head"];
  const edges: Edge[] = chain.slice(0, -1).map((source, i) => ({ id: `e${i}`, source, target: chain[i + 1] }));
  return { nodes, edges };
}
