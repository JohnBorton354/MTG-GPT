import { useEffect, useRef, useState } from "react";
import { useAppStore } from "../store";
import { useUiStore } from "../uiStore";
import LossChart from "../charts/LossChart";
import { runTrainingSimulation } from "../training/simulate";
import { startRealTraining } from "../training/realTrain";
import { dataSourceInfo, REAL_TRAINING_TIERS, type TrainingConfig, type TrainingVersion } from "../types";
import { StatusBadge, PurposeBadge } from "../components/Badges";

const DEFAULT_CONFIG: Omit<TrainingConfig, "modelId"> = {
  sourceIndex: "both",
  sampleSize: 2000,
  batchSize: 32,
  valSplit: 0.1,
  epochs: 3,
  liveVisualization: true,
};

export default function TrainingTab() {
  const models = useAppStore((s) => s.models);
  const setModelStatus = useAppStore((s) => s.setModelStatus);
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const addTrainingVersion = useAppStore((s) => s.addTrainingVersion);
  const updateTrainingVersion = useAppStore((s) => s.updateTrainingVersion);
  const removeTrainingVersion = useAppStore((s) => s.removeTrainingVersion);
  const target = useUiStore((s) => s.trainingTargetModelId);

  const [modelId, setModelId] = useState<string | null>(target ?? models[0]?.id ?? null);
  const [cfg, setCfg] = useState(DEFAULT_CONFIG);
  const [viewedVersionId, setViewedVersionId] = useState<string | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (target) setModelId(target);
  }, [target]);

  useEffect(() => () => cancelRef.current?.(), []);

  const model = models.find((m) => m.id === modelId) ?? null;
  const versions = modelId ? trainingVersions[modelId] ?? [] : [];
  const runningVersion = versions.find((v) => v.status === "running") ?? null;
  const isRunning = runningVersion != null;
  const viewed = versions.find((v) => v.id === viewedVersionId) ?? versions.at(-1) ?? null;
  const source = dataSourceInfo(cfg.sourceIndex);

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No models to train</p>
        <p className="secondary-text">Design one in the Build Model tab first.</p>
      </div>
    );
  }

  const runSimulated = (fullCfg: TrainingConfig, versionId: string) => {
    cancelRef.current = runTrainingSimulation(
      fullCfg,
      (points) => updateTrainingVersion(modelId!, versionId, { points }),
      () => {
        setModelStatus(modelId!, "trained");
        updateTrainingVersion(modelId!, versionId, { status: "done", finishedAt: Date.now() });
      }
    );
  };

  const start = async () => {
    if (!modelId || !model) return;
    const fullCfg: TrainingConfig = { ...cfg, modelId };
    const startedAt = Date.now();
    const versionId = crypto.randomUUID();
    const label = `v${versions.length + 1}`;
    const tier = model.arch.tier;
    const canUseBackend = REAL_TRAINING_TIERS.has(tier);

    setViewedVersionId(versionId);
    setModelStatus(modelId, "training");
    addTrainingVersion({
      id: versionId, modelId, label, config: fullCfg, status: "running", points: [], startedAt,
      backend: canUseBackend ? "real" : "simulated",
    });

    if (!canUseBackend) {
      runSimulated(fullCfg, versionId);
      return;
    }

    // startRealTraining's initial POST is async, so there's a window between here and
    // cancelRef actually pointing at the real handle's cancel fn. If Stop gets clicked during
    // that window, cancelRef currently holds this stub, which just flags the intent instead of
    // doing nothing - handled once the awaited call below resolves (or throws).
    let cancelledEarly = false;
    cancelRef.current = () => {
      cancelledEarly = true;
    };

    try {
      const handle = await startRealTraining(
        fullCfg, tier, model.purpose,
        (points) => updateTrainingVersion(modelId, versionId, { points }),
        (outcome, error) => {
          // Read the store directly rather than closing over the `versions` from render time -
          // this callback fires later, asynchronously, after who knows how many renders.
          const latest = useAppStore.getState().trainingVersions[modelId] ?? [];
          const hasDone = outcome === "completed" || latest.some((v) => v.status === "done");
          setModelStatus(modelId, hasDone ? "trained" : "untrained");
          updateTrainingVersion(modelId, versionId, {
            status: outcome === "completed" ? "done" : outcome,
            finishedAt: Date.now(),
            error,
          });
        }
      );
      updateTrainingVersion(modelId, versionId, { runId: handle.runId });
      if (cancelledEarly) {
        handle.cancel();
      } else {
        cancelRef.current = handle.cancel;
      }
    } catch {
      // backend unreachable, or it rejected this tier server-side (shouldn't happen given the
      // REAL_TRAINING_TIERS check above, but the backend is the source of truth) - fall back
      // to the simulated curve rather than leaving this version stuck at "running" forever,
      // unless the user already hit Stop while this was still starting.
      if (cancelledEarly) {
        const latest = useAppStore.getState().trainingVersions[modelId] ?? [];
        setModelStatus(modelId, latest.some((v) => v.status === "done") ? "trained" : "untrained");
        updateTrainingVersion(modelId, versionId, { status: "stopped", finishedAt: Date.now() });
        return;
      }
      updateTrainingVersion(modelId, versionId, { backend: "simulated" });
      runSimulated(fullCfg, versionId);
    }
  };

  const stop = () => {
    cancelRef.current?.();
    if (!modelId || !runningVersion) return;
    const hasDone = versions.some((v) => v.status === "done");
    setModelStatus(modelId, hasDone ? "trained" : "untrained");
    updateTrainingVersion(modelId, runningVersion.id, { status: "stopped" });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "48rem" }}>
      <div className="card">
        <p className="panel-title">Train a model</p>
        <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem", flexWrap: "wrap" }}>
          <select value={modelId ?? ""} onChange={(e) => setModelId(e.target.value)}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
          {model && <PurposeBadge purpose={model.purpose} />}
          {model && <StatusBadge status={model.status} />}
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.75rem", marginBottom: "0.4rem" }}>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Data source
            <select
              value={cfg.sourceIndex}
              onChange={(e) => setCfg({ ...cfg, sourceIndex: e.target.value as TrainingConfig["sourceIndex"] })}
              disabled={isRunning}
              style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
            >
              <option value="mtg-rules">mtg-rules</option>
              <option value="mtg-cards">mtg-cards</option>
              <option value="both">both</option>
            </select>
          </label>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Sample size
            <input
              type="number"
              min={100}
              step={100}
              value={cfg.sampleSize}
              disabled={isRunning}
              onChange={(e) => setCfg({ ...cfg, sampleSize: Number(e.target.value) })}
              style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
            />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Batch size
            <input
              type="number"
              min={1}
              value={cfg.batchSize}
              disabled={isRunning}
              onChange={(e) => setCfg({ ...cfg, batchSize: Number(e.target.value) })}
              style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
            />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Val split
            <input
              type="number"
              min={0}
              max={0.5}
              step={0.05}
              value={cfg.valSplit}
              disabled={isRunning}
              onChange={(e) => setCfg({ ...cfg, valSplit: Number(e.target.value) })}
              style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
            />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Epochs
            <input
              type="number"
              min={1}
              value={cfg.epochs}
              disabled={isRunning}
              onChange={(e) => setCfg({ ...cfg, epochs: Number(e.target.value) })}
              style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
            />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.8rem", display: "flex", alignItems: "center", gap: "0.4rem", marginTop: "1.3rem" }}>
            <input
              type="checkbox"
              checked={cfg.liveVisualization}
              onChange={(e) => setCfg({ ...cfg, liveVisualization: e.target.checked })}
            />
            Live visualization
          </label>
        </div>

        <p className="muted" style={{ fontSize: "0.78rem", marginBottom: "0.3rem" }}>
          <strong>Training data:</strong> {source.plainEnglish} Sample size is how many of those
          records get pulled in; batch size is how many are processed together per training step;
          val split holds back that fraction (never trained on) to measure the model on data it
          hasn't seen.
        </p>
        <div style={{ display: "flex", gap: "0.4rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <span className="muted" style={{ fontSize: "0.76rem" }}>Feeds training for:</span>
          {source.usedForTraining.map((p) => (
            <PurposeBadge key={p} purpose={p} />
          ))}
        </div>

        <p className="muted" style={{ fontSize: "0.78rem", marginBottom: "0.75rem" }}>
          <strong>Epochs:</strong> one epoch is one full pass over the sampled training set above.
          More epochs generally lower loss, until the model starts overfitting — watch for val
          loss rising while train loss keeps falling.
        </p>

        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button className="primary" onClick={() => void start()} disabled={isRunning || !modelId}>
            {isRunning ? "Training…" : "Start training"}
          </button>
          <button className="secondary" onClick={stop} disabled={!isRunning}>
            Stop
          </button>
        </div>
        {model && !REAL_TRAINING_TIERS.has(model.arch.tier) && (
          <p className="muted" style={{ fontSize: "0.78rem", marginTop: "0.5rem" }}>
            "{model.arch.tier}" has no matching backend architecture yet (only nano/small/medium/large
            do) — this run will use the simulated curve below instead of real PyTorch training.
          </p>
        )}
        {!cfg.liveVisualization && (
          <p className="muted" style={{ fontSize: "0.78rem", marginTop: "0.5rem" }}>
            Visualization off only changes the simulated path: progress is flushed in large
            batches instead of every step, so that run finishes much faster at the cost of a
            choppier chart. A real backend run always polls at a fixed interval regardless.
          </p>
        )}
      </div>

      {viewed && viewed.points.length > 0 && (
        <div className="card">
          <p className="panel-title">
            {viewed.label} loss {viewed.status === "running" ? `(step ${viewed.points.at(-1)?.step})` : `— ${viewed.status}`}
          </p>
          <LossChart points={viewed.points} />
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem" }}>
            <strong>Train loss</strong> is cross-entropy on next-token prediction over the training
            sample; <strong>val loss</strong> is the same metric measured on the held-out val split,
            the better signal for whether the model generalizes.{" "}
            {viewed.backend === "real" ? (
              <>This curve is from a real PyTorch pretraining run (<code>mtg_rag/train.py</code>, run id{" "}
                <code>{viewed.runId ?? "pending"}</code>) — not SFT, so it's next-token prediction over the
                raw corpus, not yet fine-tuned for {model ? model.purpose : "this purpose"} specifically.</>
            ) : (
              <>This curve is simulated (<code>training/simulate.ts</code>) — see PLAN.md Phase 2 for why
                (architecture has no backend yet, or the backend was unreachable when this run started).</>
            )}
            {viewed.status === "error" && viewed.error && (
              <><br /><strong>Error:</strong> {viewed.error}</>
            )}
          </p>
        </div>
      )}

      {versions.length > 0 && (
        <div className="card">
          <p className="panel-title">Trained versions ({versions.length})</p>
          <p className="muted" style={{ fontSize: "0.78rem", marginTop: "-0.4rem" }}>
            Train the same model again with a different strategy (epochs, data source, sample
            size…) to build up versions here, then compare them in the Compare tab.
          </p>
          <table>
            <thead>
              <tr>
                <th>Version</th>
                <th>Strategy</th>
                <th>Status</th>
                <th>Final loss</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {[...versions].reverse().map((v: TrainingVersion) => {
                const last = v.points.at(-1);
                return (
                  <tr key={v.id}>
                    <td style={{ fontWeight: 600 }}>{v.label}</td>
                    <td className="muted">
                      {v.config.epochs} epochs · batch {v.config.batchSize} · {v.config.sourceIndex}
                    </td>
                    <td className="secondary-text">{v.backend === "real" ? "real · " : ""}{v.status}</td>
                    <td className="tabular-nums muted">
                      {last ? `${last.loss} / ${last.valLoss ?? "—"}` : "—"}
                    </td>
                    <td style={{ display: "flex", gap: "0.4rem" }}>
                      <button className="secondary" onClick={() => setViewedVersionId(v.id)}>
                        View
                      </button>
                      <button
                        className="secondary"
                        disabled={v.status === "running"}
                        onClick={() => modelId && removeTrainingVersion(modelId, v.id)}
                      >
                        Delete
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
