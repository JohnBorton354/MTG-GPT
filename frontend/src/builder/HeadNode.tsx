import { Handle, Position, type NodeProps, type Node } from "@xyflow/react";

export interface HeadNodeData {
  label: string; // "H1", "H2", ...
  color: string; // the parent attention layer's LAYER_KINDS color, so a head visibly belongs to its layer
  sharesKv: boolean; // true when this head shares a KV projection with others (grouped-query attention) - dashed border, not a full box, so it reads as "lighter-weight" than a full head
  [key: string]: unknown;
}

export type HeadNode = Node<HeadNodeData>;

/** A single attention head, small enough that a dozen of them fit in one layer's column
 * without dominating the diagram - archDiagram.ts positions these below their parent layer's
 * BlockNode and draws the head-to-head edges between consecutive attention layers. */
export default function HeadNode({ data }: NodeProps<HeadNode>) {
  return (
    <div
      style={{
        background: "var(--surface-1)",
        border: `1.5px ${data.sharesKv ? "dashed" : "solid"} ${data.color}`,
        borderRadius: "50%",
        width: "34px",
        height: "34px",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: "0.66rem",
        fontWeight: 600,
        color: data.color,
      }}
    >
      <Handle type="target" position={Position.Top} style={{ background: data.color, width: "5px", height: "5px" }} />
      {data.label}
      <Handle type="source" position={Position.Bottom} style={{ background: data.color, width: "5px", height: "5px" }} />
    </div>
  );
}
