import { useMemo, useState } from "react";
import { ReactFlow, Background, Controls, type Edge } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import BlockNode, { type BlockNode as BlockNodeType } from "../builder/BlockNode";
import {
  ARCH_PRESETS,
  LAYER_KINDS,
  MODEL_PURPOSES,
  archValidationError,
  defaultArchConfig,
  defaultLayer,
  estimateParamCount,
  formatParamCount,
  layerKindInfo,
  layerParamCount,
  purposeInfo,
  type ArchConfig,
  type LayerBlock,
  type LayerKind,
  type PresetId,
  type Purpose,
} from "../types";
import { useAppStore } from "../store";

const nodeTypes = { block: BlockNode };
const PRESET_IDS = Object.keys(ARCH_PRESETS) as PresetId[];
const GLOBAL_FIELDS = [
  ["nEmbd", "Embedding dim (n_embd)"],
  ["blockSize", "Context length (block_size)"],
  ["vocabSize", "Vocab size"],
] as const;

// A diagram node per layer in sequence, so a heterogeneous stack is visibly heterogeneous
// rather than collapsed into one "Block x N" node.
function archDiagram(cfg: ArchConfig): { nodes: BlockNodeType[]; edges: Edge[] } {
  const nodes: BlockNodeType[] = [
    {
      id: "embed",
      type: "block",
      position: { x: 0, y: 60 },
      data: { label: "Token + Positional Embedding", kind: "embedding", detail: `vocab ${cfg.vocabSize} x d${cfg.nEmbd}` },
    },
    ...cfg.layers.map((layer, i) => {
      const info = layerKindInfo(layer.kind);
      const sizeDetail =
        layer.kind === "attention"
          ? `${layer.nHead} heads`
          : layer.kind === "mlp"
          ? `${layer.hiddenMult}x hidden`
          : layer.kind === "conv1d"
          ? `kernel ${layer.kernelSize}`
          : "scale+bias only";
      return {
        id: layer.id,
        type: "block",
        position: { x: 280 + i * 220, y: 60 },
        data: {
          label: `${info.label} #${i + 1}`,
          kind: layer.kind,
          detail: `${sizeDetail} · ~${formatParamCount(layerParamCount(layer, cfg.nEmbd))}`,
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

function LayerSizeInput({ layer, nEmbd, onChange }: { layer: LayerBlock; nEmbd: number; onChange: (patch: Partial<LayerBlock>) => void }) {
  if (layer.kind === "attention") {
    return (
      <input
        type="number"
        min={1}
        value={layer.nHead}
        onChange={(e) => onChange({ nHead: Number(e.target.value) } as Partial<LayerBlock>)}
        title="Attention heads"
        style={{ width: "4rem" }}
      />
    );
  }
  if (layer.kind === "mlp") {
    return (
      <input
        type="number"
        min={1}
        value={layer.hiddenMult}
        onChange={(e) => onChange({ hiddenMult: Number(e.target.value) } as Partial<LayerBlock>)}
        title="Hidden-layer expansion ratio"
        style={{ width: "4rem" }}
      />
    );
  }
  if (layer.kind === "conv1d") {
    return (
      <input
        type="number"
        min={1}
        value={layer.kernelSize}
        onChange={(e) => onChange({ kernelSize: Number(e.target.value) } as Partial<LayerBlock>)}
        title="Kernel size"
        style={{ width: "4rem" }}
      />
    );
  }
  return <span className="muted" style={{ fontSize: "0.72rem" }}>d{nEmbd} only</span>;
}

export default function BuilderTab() {
  const [cfg, setCfg] = useState<ArchConfig>(defaultArchConfig("nano"));
  const [addKind, setAddKind] = useState<LayerKind>("attention");
  const [name, setName] = useState("");
  const [purpose, setPurpose] = useState<Purpose>(MODEL_PURPOSES[0]);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const addModel = useAppStore((s) => s.addModel);

  const paramCount = useMemo(() => estimateParamCount(cfg), [cfg]);
  const { nodes, edges } = useMemo(() => archDiagram(cfg), [cfg]);
  const validationError = archValidationError(cfg);
  const canSave = name.trim().length > 0 && !validationError;

  const applyPreset = (id: PresetId) => setCfg(defaultArchConfig(id));
  const setGlobalField = (field: keyof Pick<ArchConfig, "nEmbd" | "blockSize" | "vocabSize">, value: number) =>
    setCfg((c) => ({ ...c, tier: "custom", [field]: value }));

  const addLayer = () => setCfg((c) => ({ ...c, tier: "custom", layers: [...c.layers, defaultLayer(addKind)] }));
  const removeLayer = (id: string) =>
    setCfg((c) => ({ ...c, tier: "custom", layers: c.layers.filter((l) => l.id !== id) }));
  const updateLayer = (id: string, patch: Partial<LayerBlock>) =>
    setCfg((c) => ({
      ...c,
      tier: "custom",
      layers: c.layers.map((l) => (l.id === id ? ({ ...l, ...patch } as LayerBlock) : l)),
    }));
  const moveLayer = (id: string, dir: -1 | 1) =>
    setCfg((c) => {
      const i = c.layers.findIndex((l) => l.id === id);
      const j = i + dir;
      if (i < 0 || j < 0 || j >= c.layers.length) return c;
      const layers = [...c.layers];
      [layers[i], layers[j]] = [layers[j], layers[i]];
      return { ...c, tier: "custom", layers };
    });

  const saveModel = () => {
    if (!canSave) return;
    addModel({
      id: crypto.randomUUID(),
      name: name.trim(),
      purpose,
      status: "untrained",
      createdAt: Date.now(),
      arch: cfg,
      paramCount,
    });
    setSavedMsg(`Saved "${name.trim()}" to Models (untrained, ~${formatParamCount(paramCount)} params).`);
    setName("");
  };

  return (
    <div style={{ display: "flex", gap: "1rem", height: "100%" }}>
      <div style={{ width: "19rem", flexShrink: 0, overflow: "auto" }}>
        <p className="panel-title">Architecture</p>
        <p className="muted" style={{ fontSize: "0.78rem", marginTop: "-0.4rem" }}>
          Design a decoder-only transformer, 1M-50M params, from a sequence of hidden-layer
          blocks. Pick a preset or build a custom stack by hand below.
        </p>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.35rem", margin: "0.6rem 0" }}>
          {PRESET_IDS.map((id) => (
            <button
              key={id}
              className={cfg.tier === id ? "primary" : "secondary"}
              onClick={() => applyPreset(id)}
              style={{ fontSize: "0.74rem", padding: "0.35rem 0.3rem" }}
            >
              {ARCH_PRESETS[id].label}
            </button>
          ))}
        </div>
        <p className="muted" style={{ fontSize: "0.74rem", marginTop: 0 }}>
          {cfg.tier === "custom" ? "Custom — hand-edited layer stack." : ARCH_PRESETS[cfg.tier].description}
        </p>

        {GLOBAL_FIELDS.map(([field, label]) => (
          <label
            key={field}
            className="secondary-text"
            style={{ fontSize: "0.8rem", display: "block", marginBottom: "0.5rem" }}
          >
            {label}
            <input
              type="number"
              min={1}
              value={cfg[field]}
              onChange={(e) => setGlobalField(field, Number(e.target.value))}
              style={{ display: "block", width: "100%", marginTop: "0.2rem" }}
            />
          </label>
        ))}

        {validationError && <p className="error-banner" style={{ fontSize: "0.78rem" }}>{validationError}</p>}

        <div className="card" style={{ marginTop: "0.5rem" }}>
          <p className="panel-title" style={{ marginBottom: "0.2rem" }}>
            ~{formatParamCount(paramCount)} parameters
          </p>
          <p className="muted" style={{ fontSize: "0.74rem" }}>
            (vocab*d + block_size*d, tied embedding/output) + sum of every layer's own param cost
            below — biases omitted.
          </p>
        </div>
      </div>

      <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: "0.6rem", minWidth: 0 }}>
        <div className="card" style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
          <input
            type="text"
            placeholder="Model name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            style={{ flex: "1 1 10rem" }}
          />
          <select value={purpose} onChange={(e) => setPurpose(e.target.value as Purpose)}>
            {MODEL_PURPOSES.map((p) => (
              <option key={p} value={p}>
                {purposeInfo(p).label}
              </option>
            ))}
          </select>
          <button className="primary" disabled={!canSave} onClick={saveModel}>
            Save as untrained model
          </button>
          {savedMsg && <span className="secondary-text" style={{ fontSize: "0.82rem" }}>{savedMsg}</span>}
        </div>

        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.5rem" }}>
            <p className="panel-title" style={{ margin: 0 }}>
              Layers ({cfg.layers.length})
            </p>
            <div style={{ display: "flex", gap: "0.4rem" }}>
              <select aria-label="Layer kind to add" value={addKind} onChange={(e) => setAddKind(e.target.value as LayerKind)}>
                {LAYER_KINDS.map((k) => (
                  <option key={k.id} value={k.id}>
                    {k.label}
                  </option>
                ))}
              </select>
              <button className="secondary" onClick={addLayer} style={{ fontSize: "0.82rem" }}>
                + Add layer
              </button>
            </div>
          </div>
          <p className="muted" style={{ fontSize: "0.74rem", marginTop: "-0.2rem" }}>
            {layerKindInfo(addKind).description}
          </p>

          {cfg.layers.length === 0 ? (
            <p className="muted" style={{ fontSize: "0.82rem" }}>No layers yet — add one above.</p>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.3rem", maxHeight: "11rem", overflow: "auto" }}>
              {cfg.layers.map((layer, i) => {
                const info = layerKindInfo(layer.kind);
                return (
                  <div
                    key={layer.id}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "0.5rem",
                      borderLeft: `4px solid ${info.color}`,
                      background: "var(--surface-2)",
                      borderRadius: "4px",
                      padding: "0.3rem 0.5rem",
                      fontSize: "0.82rem",
                    }}
                  >
                    <span className="muted" style={{ width: "1.2rem" }}>{i + 1}</span>
                    <span style={{ fontWeight: 600, width: "3.2rem" }}>{info.shortLabel}</span>
                    <LayerSizeInput layer={layer} nEmbd={cfg.nEmbd} onChange={(patch) => updateLayer(layer.id, patch)} />
                    <span className="muted" style={{ marginLeft: "auto", fontSize: "0.76rem" }}>
                      ~{formatParamCount(layerParamCount(layer, cfg.nEmbd))}
                    </span>
                    <button className="secondary" style={{ padding: "0.1rem 0.4rem" }} disabled={i === 0} onClick={() => moveLayer(layer.id, -1)}>
                      ↑
                    </button>
                    <button className="secondary" style={{ padding: "0.1rem 0.4rem" }} disabled={i === cfg.layers.length - 1} onClick={() => moveLayer(layer.id, 1)}>
                      ↓
                    </button>
                    <button className="secondary" style={{ padding: "0.1rem 0.4rem" }} onClick={() => removeLayer(layer.id)}>
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div style={{ flex: 1, border: "1px solid var(--border)", borderRadius: "8px", background: "var(--surface-1)" }}>
          <ReactFlow
            key={`${cfg.tier}-${cfg.layers.length}`}
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            nodesDraggable={false}
            nodesConnectable={false}
            elementsSelectable={false}
            fitView
          >
            <Background />
            <Controls showInteractive={false} />
          </ReactFlow>
        </div>
      </div>
    </div>
  );
}
