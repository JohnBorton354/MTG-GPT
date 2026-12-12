import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";
import { DIAGRAM_NODE_COLOR } from "../data/blockDefs";
import type { LayerKind } from "../types";

export interface DiagramNodeData {
  label: string;
  kind: "embedding" | "head" | LayerKind;
  detail?: string;
  [key: string]: unknown;
}

export type BlockNode = Node<DiagramNodeData>;

export default function BlockNode({ data }: NodeProps<BlockNode>) {
  const color = DIAGRAM_NODE_COLOR[data.kind] ?? "var(--series-blue)";
  return (
    <div
      style={{
        background: "var(--surface-1)",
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
      <div style={{ fontWeight: 600 }}>{data.label}</div>
      {data.detail && (
        <div className="muted" style={{ fontSize: "0.72rem", marginTop: "0.15rem" }}>
          {data.detail}
        </div>
      )}
      <Handle type="source" position={Position.Right} style={{ background: color }} />
    </div>
  );
}
