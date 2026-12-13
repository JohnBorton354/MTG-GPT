import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import { DIAGRAM_NODE_COLOR } from "../data/blockDefs";
import type { LayerKind } from "../types";

export interface DiagramNodeData {
  label: string;
  kind: "embedding" | "head" | LayerKind;
  detail?: string;
  // Normalized (0-1) per-layer activation magnitude from the Training tab's live diagram -
  // see builder/archDiagram.ts's normalizeIntensities. Undefined in the Build Model tab's
  // static preview (no training has happened to measure anything).
  intensity?: number;
  [key: string]: unknown;
}

export type BlockNode = Node<DiagramNodeData>;

export default function BlockNode({ data }: NodeProps<BlockNode>) {
  const color = DIAGRAM_NODE_COLOR[data.kind] ?? "var(--series-blue)";
  // color-mix tints the node's background toward its own category color, proportional to
  // intensity - capped at 60% mix so label text stays readable even at intensity 1.
  const background =
    data.intensity != null
      ? `color-mix(in srgb, ${color} ${Math.round(data.intensity * 60)}%, var(--surface-1))`
      : "var(--surface-1)";
  return (
    <div
      style={{
        background,
        border: "1px solid var(--border)",
        borderLeft: `4px solid ${color}`,
        borderRadius: "6px",
        padding: "0.5rem 0.7rem",
        minWidth: "170px",
        boxShadow: "0 1px 2px rgba(0,0,0,0.08)",
        fontSize: "0.82rem",
      }}
    >
      <Handle type="target" position={Position.Left} style={{ background: color }} />
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "0.4rem" }}>
        <div style={{ fontWeight: 600 }}>{data.label}</div>
        {data.intensity != null && (
          <span className="muted" style={{ fontSize: "0.68rem", flexShrink: 0 }} title="Normalized mean |activation|, this snapshot">
            {data.intensity.toFixed(2)}
          </span>
        )}
      </div>
      {data.detail && (
        <div className="muted" style={{ fontSize: "0.72rem", marginTop: "0.15rem" }}>
          {data.detail}
        </div>
      )}
      <Handle type="source" position={Position.Right} style={{ background: color }} />
    </div>
  );
}
