import { useMemo, useState } from "react";
import { ReactFlow, Background, Controls } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import BlockNode from "../builder/BlockNode";
import { archDiagram } from "../builder/archDiagram";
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

// Recommended combinations, shown in the Layer guide card below. Each per-kind purpose
// explanation already lives in LAYER_KINDS (types.ts) - this is specifically about how kinds
// combine, which doesn't fit any one kind's own description.
const RECOMMENDED_COMBOS = [
  "Attention + MLP (the standard block) — reliable default, scales predictably.",
  "Conv1d + attention — local pattern detection feeding global reasoning; cheaper than pure attention at the same depth.",
  "Local + (occasional) global attention — cheap long-range mixing most of the time, full attention periodically for genuinely long-range reasoning (the pattern behind models like Mistral; see the \"Modern Mix\" preset).",
  "Gated MLP in place of MLP — more expressive feedforward per parameter at matched hidden_mult defaults; raise hidden_mult further only with the 50% extra cost in mind.",
  "RMSNorm in place of LayerNorm — slightly cheaper, used in most modern LLMs; functionally close to LayerNorm at this project's scale.",
  "Grouped-query attention (fewer KV heads than heads) — reduces attention's K/V parameter cost; its usual payoff (smaller inference KV-cache) isn't realized here since generation doesn't use a KV-cache yet — included for the parameter-sharing tradeoff itself.",
];

function LayerSizeInput({ layer, nEmbd, onChange }: { layer: LayerBlock; nEmbd: number; onChange: (patch: Partial<LayerBlock>) => void }) {
  if (layer.kind === "attention") {
    return (
      <span style={{ display: "flex", gap: "0.3rem" }}>
        <input
          type="number"
          min={1}
          value={layer.nHead}
          onChange={(e) => onChange({ nHead: Number(e.target.value) } as Partial<LayerBlock>)}
          title="Attention heads"
          style={{ width: "3.2rem" }}
        />
        <input
          type="number"
          min={1}
          value={layer.nKvHead ?? layer.nHead}
          onChange={(e) => onChange({ nKvHead: Number(e.target.value) } as Partial<LayerBlock>)}
          title="KV heads (grouped-query attention; equal to Attention heads = standard multi-head attention)"
          style={{ width: "3.2rem" }}
        />
      </span>
    );
  }
  if (layer.kind === "local_attention") {
    return (
      <span style={{ display: "flex", gap: "0.3rem" }}>
        <input
          type="number"
          min={1}
          value={layer.nHead}
          onChange={(e) => onChange({ nHead: Number(e.target.value) } as Partial<LayerBlock>)}
          title="Attention heads"
          style={{ width: "3.2rem" }}
        />
        <input
          type="number"
          min={1}
          value={layer.windowSize}
          onChange={(e) => onChange({ windowSize: Number(e.target.value) } as Partial<LayerBlock>)}
          title="Window size (how many recent positions each token can attend to)"
          style={{ width: "3.2rem" }}
        />
      </span>
    );
  }
  if (layer.kind === "mlp" || layer.kind === "gated_mlp") {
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
      <span style={{ display: "flex", gap: "0.3rem", alignItems: "center" }}>
        <input
          type="number"
          min={1}
          value={layer.kernelSize}
          onChange={(e) => onChange({ kernelSize: Number(e.target.value) } as Partial<LayerBlock>)}
          title="Kernel size"
          style={{ width: "3.2rem" }}
        />
        <label
          className="secondary-text"
          style={{ display: "flex", alignItems: "center", gap: "0.15rem", fontSize: "0.68rem" }}
          title="Depthwise: one filter per channel, cheaper, but can't mix information across channels"
        >
          <input
            type="checkbox"
            checked={layer.depthwise ?? false}
            onChange={(e) => onChange({ depthwise: e.target.checked } as Partial<LayerBlock>)}
          />
          DW
        </label>
      </span>
    );
  }
  // norm
  return (
    <select
      value={layer.variant ?? "layer"}
      onChange={(e) => onChange({ variant: e.target.value as "layer" | "rms" } as Partial<LayerBlock>)}
      title={`d${nEmbd} - scale only (RMSNorm) or scale+bias (LayerNorm)`}
      style={{ width: "5.5rem", fontSize: "0.76rem" }}
    >
      <option value="layer">LayerNorm</option>
      <option value="rms">RMSNorm</option>
    </select>
  );
}

export default function BuilderTab() {
  const [cfg, setCfg] = useState<ArchConfig>(defaultArchConfig("nano"));
  const [addKind, setAddKind] = useState<LayerKind>("attention");
  const [name, setName] = useState("");
  const [purpose, setPurpose] = useState<Purpose>(MODEL_PURPOSES[0]);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [guideOpen, setGuideOpen] = useState(false);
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

        <div className="card" style={{ marginTop: "0.5rem" }}>
          <p
            className="panel-title"
            style={{ marginBottom: guideOpen ? "0.4rem" : 0, cursor: "pointer", userSelect: "none" }}
            onClick={() => setGuideOpen((o) => !o)}
          >
            Layer guide {guideOpen ? "▲" : "▼"}
          </p>
          {guideOpen && (
            <>
              <ul className="secondary-text" style={{ fontSize: "0.76rem", margin: 0, paddingLeft: "1.1rem" }}>
                {LAYER_KINDS.map((k) => (
                  <li key={k.id} style={{ marginBottom: "0.4rem" }}>
                    <strong style={{ color: k.color }}>{k.label}:</strong> {k.description}
                  </li>
                ))}
              </ul>
              <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem", marginBottom: "0.2rem" }}>
                Recommended combinations:
              </p>
              <ul className="secondary-text" style={{ fontSize: "0.76rem", margin: 0, paddingLeft: "1.1rem" }}>
                {RECOMMENDED_COMBOS.map((c) => (
                  <li key={c} style={{ marginBottom: "0.3rem" }}>{c}</li>
                ))}
              </ul>
            </>
          )}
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
                    <span style={{ fontWeight: 600, width: "4.4rem", fontSize: "0.76rem" }}>{info.shortLabel}</span>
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
