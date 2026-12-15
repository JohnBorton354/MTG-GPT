import { useState } from "react";
import { useAppStore } from "../store";
import { useUiStore } from "../uiStore";
import { StatusBadge, PurposeBadge } from "../components/Badges";
import {
  BASE_MODELS,
  MODEL_PURPOSES,
  baseModelInfo,
  describeLayers,
  formatParamCount,
  layerKindInfo,
  layerParamCount,
  purposeInfo,
  type ModelDef,
  type Purpose,
} from "../types";
import { formatDuration } from "../utils/duration";

const STATUS_ORDER: ModelDef["status"][] = ["untrained", "training", "paused", "trained"];

function ModelRow({
  m, versionCount, lastDuration, isExpanded, onToggleExpand, onDelete, onTrain,
}: {
  m: ModelDef;
  versionCount: number;
  lastDuration: string | null;
  isExpanded: boolean;
  onToggleExpand: () => void;
  onDelete: () => void;
  onTrain: () => void;
}) {
  const [confirmingDelete, setConfirmingDelete] = useState(false);

  return (
    <div className="card">
      <div style={{ display: "flex", alignItems: "center", gap: "0.9rem" }}>
        <div style={{ flex: 1 }}>
          <div style={{ fontWeight: 600 }}>{m.name}</div>
          <div className="muted" style={{ fontSize: "0.78rem" }}>
            {m.kind === "lora_adapter"
              ? `LoRA (r=${m.loraConfig.r}, alpha=${m.loraConfig.alpha}) on ${baseModelInfo(m.baseModelId)?.label ?? m.baseModelId} · ${m.mode === "pretrain" ? "domain-adaptive pretraining" : "instruction SFT"}`
              : `${describeLayers(m.arch.layers)} · d${m.arch.nEmbd} · ~${formatParamCount(m.paramCount)} params`}
            {" · "}
            {versionCount > 0 ? `${versionCount} trained version${versionCount === 1 ? "" : "s"}` : "no trained versions"}
            {lastDuration && ` (last took ${lastDuration})`} · created {new Date(m.createdAt).toLocaleString()}
          </div>
        </div>
        <PurposeBadge purpose={m.purpose} />
        <StatusBadge status={m.status} />
        <button className="secondary" onClick={onToggleExpand}>
          {isExpanded ? "Hide details" : "Details"}
        </button>
        <button className="secondary" onClick={onTrain} disabled={m.status === "training"}>
          Train
        </button>
        {confirmingDelete ? (
          <>
            <span className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Delete "{m.name}" and all its trained versions?
            </span>
            <button
              className="secondary"
              style={{ color: "var(--status-critical)", borderColor: "var(--status-critical)" }}
              onClick={() => {
                onDelete();
                setConfirmingDelete(false);
              }}
            >
              Confirm delete
            </button>
            <button className="secondary" onClick={() => setConfirmingDelete(false)}>
              Cancel
            </button>
          </>
        ) : (
          <button className="secondary" onClick={() => setConfirmingDelete(true)}>
            Delete
          </button>
        )}
      </div>

      {isExpanded && (
        <div style={{ marginTop: "0.75rem", paddingTop: "0.75rem", borderTop: "1px solid var(--border)" }}>
          <p className="secondary-text" style={{ fontSize: "0.82rem", marginTop: 0 }}>
            {purposeInfo(m.purpose).description}
          </p>
          {m.kind === "lora_adapter" ? (
            <div style={{ fontSize: "0.78rem" }}>
              <p className="muted" style={{ marginBottom: "0.3rem" }}>
                Base: {baseModelInfo(m.baseModelId)?.label ?? m.baseModelId} ({baseModelInfo(m.baseModelId)?.license ?? "license unknown"})
              </p>
              <p className="muted" style={{ margin: 0 }}>
                r={m.loraConfig.r} · alpha={m.loraConfig.alpha} · dropout={m.loraConfig.dropout} · mode={m.mode}
              </p>
            </div>
          ) : (
            <>
              <p className="muted" style={{ fontSize: "0.76rem", marginBottom: "0.4rem" }}>
                Layer sequence (embed → layers → tied LM head):
              </p>
              <div style={{ display: "flex", flexDirection: "column", gap: "0.2rem" }}>
                {m.arch.layers.map((layer, i) => {
                  const info = layerKindInfo(layer.kind);
                  return (
                    <div
                      key={layer.id}
                      style={{
                        display: "flex", gap: "0.5rem", alignItems: "center", fontSize: "0.78rem",
                        borderLeft: `3px solid ${info.color}`, paddingLeft: "0.5rem",
                      }}
                    >
                      <span className="muted">{i + 1}.</span>
                      <span style={{ fontWeight: 600 }}>{info.label}</span>
                      <span className="muted">~{formatParamCount(layerParamCount(layer, m.arch.nEmbd))}</span>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}

export default function ModelsTab() {
  const models = useAppStore((s) => s.models);
  const removeModel = useAppStore((s) => s.removeModel);
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const loraRuns = useAppStore((s) => s.loraRuns);
  const goToTraining = useUiStore((s) => s.goToTraining);
  const [sortBy, setSortBy] = useState<"status" | "purpose" | "createdAt">("status");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const sortModels = (list: ModelDef[]) => {
    const copy = [...list];
    if (sortBy === "status") copy.sort((a, b) => STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status));
    else if (sortBy === "purpose") copy.sort((a, b) => a.purpose.localeCompare(b.purpose));
    else copy.sort((a, b) => b.createdAt - a.createdAt);
    return copy;
  };

  const customModels = sortModels(models.filter((m) => m.kind !== "lora_adapter"));
  const adapterModels = sortModels(models.filter((m) => m.kind === "lora_adapter"));

  const byPurpose = (list: ModelDef[]) =>
    MODEL_PURPOSES.map((p) => [p, list.filter((m) => m.purpose === p)] as const).filter(([, l]) => l.length > 0);

  const adaptersByBase = BASE_MODELS.map((b) => ({
    base: b,
    adapters: adapterModels.filter((m) => m.kind === "lora_adapter" && m.baseModelId === b.id),
  })).filter((g) => g.adapters.length > 0);

  const rowProps = (m: ModelDef) => {
    const versions = m.kind === "lora_adapter" ? loraRuns[m.id] ?? [] : trainingVersions[m.id] ?? [];
    const done = versions.filter((v) => v.status === "done");
    const last = [...done].reverse()[0];
    return {
      versionCount: done.length,
      lastDuration: last?.finishedAt ? formatDuration(last.startedAt, last.finishedAt) : null,
      isExpanded: expandedId === m.id,
      onToggleExpand: () => setExpandedId(expandedId === m.id ? null : m.id),
      onDelete: () => removeModel(m.id),
      onTrain: () => goToTraining(m.id),
    };
  };

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No models yet</p>
        <p className="secondary-text">
          Go to the Build Model tab to design one — custom (from-scratch) or a LoRA adapter on a
          pretrained base — it'll land here marked untrained.
        </p>
      </div>
    );
  }

  return (
    <div style={{ maxWidth: "60rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.75rem" }}>
        <p className="panel-title" style={{ margin: 0 }}>
          Models ({models.length})
        </p>
        <label className="secondary-text" style={{ fontSize: "0.82rem" }}>
          Sort by{" "}
          <select value={sortBy} onChange={(e) => setSortBy(e.target.value as typeof sortBy)}>
            <option value="status">Status</option>
            <option value="purpose">Purpose</option>
            <option value="createdAt">Newest</option>
          </select>
        </label>
      </div>

      {customModels.length > 0 && (
        <div style={{ marginBottom: "1.5rem" }}>
          <p className="panel-title" style={{ fontSize: "0.95rem" }}>
            Custom (from-scratch) models
          </p>
          {byPurpose(customModels).map(([purpose, list]) => (
            <div key={purpose} style={{ marginBottom: "0.9rem" }}>
              <p className="muted" style={{ fontSize: "0.76rem", textTransform: "uppercase", letterSpacing: "0.03em" }}>
                {purposeInfo(purpose as Purpose).label}
              </p>
              <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                {list.map((m) => (
                  <ModelRow key={m.id} m={m} {...rowProps(m)} />
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {adaptersByBase.length > 0 && (
        <div>
          <p className="panel-title" style={{ fontSize: "0.95rem" }}>
            Prebuilt base models (LoRA adapters)
          </p>
          {adaptersByBase.map(({ base, adapters }) => (
            <div key={base.id} className="card" style={{ marginBottom: "0.75rem" }}>
              <p style={{ fontWeight: 600, margin: "0 0 0.2rem" }}>{base.label}</p>
              <p className="muted" style={{ fontSize: "0.74rem", marginTop: 0, marginBottom: "0.6rem" }}>
                {base.license} · ~{base.approxParams} params · ~{base.approxVramGb}GB VRAM · {adapters.length} adaptation
                {adapters.length === 1 ? "" : "s"} created
              </p>
              {byPurpose(adapters).map(([purpose, list]) => (
                <div key={purpose} style={{ marginBottom: "0.6rem" }}>
                  <p className="muted" style={{ fontSize: "0.72rem", textTransform: "uppercase", letterSpacing: "0.03em" }}>
                    {purposeInfo(purpose as Purpose).label}
                  </p>
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem" }}>
                    {list.map((m) => (
                      <ModelRow key={m.id} m={m} {...rowProps(m)} />
                    ))}
                  </div>
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
