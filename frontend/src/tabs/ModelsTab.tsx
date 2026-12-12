import { useMemo, useState } from "react";
import { useAppStore } from "../store";
import { useUiStore } from "../uiStore";
import { StatusBadge, PurposeBadge } from "../components/Badges";
import { describeLayers, formatParamCount, layerKindInfo, layerParamCount, purposeInfo, type ModelDef } from "../types";

const STATUS_ORDER: ModelDef["status"][] = ["untrained", "training", "trained"];

export default function ModelsTab() {
  const models = useAppStore((s) => s.models);
  const removeModel = useAppStore((s) => s.removeModel);
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const goToTraining = useUiStore((s) => s.goToTraining);
  const [sortBy, setSortBy] = useState<"status" | "purpose" | "createdAt">("status");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const sorted = useMemo(() => {
    const copy = [...models];
    if (sortBy === "status") {
      copy.sort((a, b) => STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status));
    } else if (sortBy === "purpose") {
      copy.sort((a, b) => a.purpose.localeCompare(b.purpose));
    } else {
      copy.sort((a, b) => b.createdAt - a.createdAt);
    }
    return copy;
  }, [models, sortBy]);

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No models yet</p>
        <p className="secondary-text">Go to the Build Model tab to design one — it'll land here marked untrained.</p>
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

      <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
        {sorted.map((m) => {
          const versions = trainingVersions[m.id] ?? [];
          const doneCount = versions.filter((v) => v.status === "done").length;
          const isExpanded = expandedId === m.id;
          return (
            <div key={m.id} className="card">
              <div style={{ display: "flex", alignItems: "center", gap: "0.9rem" }}>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 600 }}>{m.name}</div>
                  <div className="muted" style={{ fontSize: "0.78rem" }}>
                    {describeLayers(m.arch.layers)} · d{m.arch.nEmbd} · ~{formatParamCount(m.paramCount)} params ·{" "}
                    {doneCount > 0 ? `${doneCount} trained version${doneCount === 1 ? "" : "s"}` : "no trained versions"} ·
                    created {new Date(m.createdAt).toLocaleString()}
                  </div>
                </div>
                <PurposeBadge purpose={m.purpose} />
                <StatusBadge status={m.status} />
                <button className="secondary" onClick={() => setExpandedId(isExpanded ? null : m.id)}>
                  {isExpanded ? "Hide details" : "Details"}
                </button>
                <button className="secondary" onClick={() => goToTraining(m.id)} disabled={m.status === "training"}>
                  Train
                </button>
                <button className="secondary" onClick={() => removeModel(m.id)}>
                  Delete
                </button>
              </div>

              {isExpanded && (
                <div style={{ marginTop: "0.75rem", paddingTop: "0.75rem", borderTop: "1px solid var(--border)" }}>
                  <p className="secondary-text" style={{ fontSize: "0.82rem", marginTop: 0 }}>
                    {purposeInfo(m.purpose).description}
                  </p>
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
                            display: "flex",
                            gap: "0.5rem",
                            alignItems: "center",
                            fontSize: "0.78rem",
                            borderLeft: `3px solid ${info.color}`,
                            paddingLeft: "0.5rem",
                          }}
                        >
                          <span className="muted">{i + 1}.</span>
                          <span style={{ fontWeight: 600 }}>{info.label}</span>
                          <span className="muted">~{formatParamCount(layerParamCount(layer, m.arch.nEmbd))}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
