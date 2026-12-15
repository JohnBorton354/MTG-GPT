import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { ReactFlow, Background, Controls } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useAppStore } from "../store";
import { useUiStore } from "../uiStore";
import LossChart from "../charts/LossChart";
import MetricChart from "../charts/MetricChart";
import BlockNode from "../builder/BlockNode";
import HeadNode from "../builder/HeadNode";
import { archDiagram } from "../builder/archDiagram";
import { runTrainingSimulation } from "../training/simulate";
import { startRealTraining } from "../training/realTrain";
import { startRealLora, resumeRealLora, type RealLoraHandle } from "../training/realLora";
import { generateLora } from "../api";
import {
  baseModelInfo,
  dataSourceInfo,
  type LoraAdapterModelDef,
  type LoraRun,
  type ScratchModelDef,
  type TrainingConfig,
  type TrainingPoint,
  type TrainingVersion,
} from "../types";
import { StatusBadge, PurposeBadge } from "../components/Badges";
import { formatDuration } from "../utils/duration";

const nodeTypes = { block: BlockNode, headUnit: HeadNode };

// The 4 "advanced" fields mirror mtg_rag/train.py's TrainConfig dataclass defaults exactly
// (lr=3e-4, warmup_steps=20, weight_decay=0.1, grad_clip=1.0) - pre-filling them here rather
// than leaving them undefined means the Advanced section shows real numbers a user can tweak,
// with zero behavior change for anyone who never opens it.
const DEFAULT_CONFIG: Omit<TrainingConfig, "modelId"> = {
  sourceIndex: "both",
  sampleSize: 2000,
  batchSize: 32,
  valSplit: 0.1,
  epochs: 3,
  liveVisualization: true,
  learningRate: 3e-4,
  warmupSteps: 20,
  weightDecay: 0.1,
  gradClip: 1.0,
};

export default function TrainingTab() {
  const models = useAppStore((s) => s.models);
  const target = useUiStore((s) => s.trainingTargetModelId);
  const [modelId, setModelId] = useState<string | null>(target ?? models[0]?.id ?? null);

  useEffect(() => {
    if (target) setModelId(target);
  }, [target]);

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No models to train</p>
        <p className="secondary-text">Design one in the Build Model tab first.</p>
      </div>
    );
  }

  const model = models.find((m) => m.id === modelId) ?? null;
  const picker = (
    <select value={modelId ?? ""} onChange={(e) => setModelId(e.target.value)}>
      {models.map((m) => (
        <option key={m.id} value={m.id}>
          {m.name}
          {m.kind === "lora_adapter" ? " (LoRA)" : ""}
        </option>
      ))}
    </select>
  );

  if (model?.kind === "lora_adapter") return <LoraTrainingPanel model={model} picker={picker} />;
  if (model) return <ScratchTrainingPanel model={model} picker={picker} />;
  return null;
}

// ========== Custom (from-scratch) training - unchanged behavior, just split out of the
// combined component so it can live alongside LoraTrainingPanel without branching mid-render ==========

function ScratchTrainingPanel({ model, picker }: { model: ScratchModelDef; picker: ReactNode }) {
  const modelId = model.id;
  const setModelStatus = useAppStore((s) => s.setModelStatus);
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const addTrainingVersion = useAppStore((s) => s.addTrainingVersion);
  const updateTrainingVersion = useAppStore((s) => s.updateTrainingVersion);
  const removeTrainingVersion = useAppStore((s) => s.removeTrainingVersion);

  const [cfg, setCfg] = useState(DEFAULT_CONFIG);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [viewedVersionId, setViewedVersionId] = useState<string | null>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  useEffect(() => () => cancelRef.current?.(), []);

  const versions = trainingVersions[modelId] ?? [];
  const runningVersion = versions.find((v) => v.status === "running") ?? null;
  const isRunning = runningVersion != null;
  const viewed = versions.find((v) => v.id === viewedVersionId) ?? versions.at(-1) ?? null;
  const source = dataSourceInfo(cfg.sourceIndex);
  const diagram = useMemo(() => archDiagram(model.arch, viewed?.layerStats), [model, viewed?.layerStats]);

  const runSimulated = (fullCfg: TrainingConfig, versionId: string) => {
    cancelRef.current = runTrainingSimulation(
      fullCfg,
      (points) => updateTrainingVersion(modelId, versionId, { points }),
      () => {
        setModelStatus(modelId, "trained");
        updateTrainingVersion(modelId, versionId, { status: "done", finishedAt: Date.now() });
      }
    );
  };

  const start = async () => {
    const fullCfg: TrainingConfig = { ...cfg, modelId };
    const startedAt = Date.now();
    const versionId = crypto.randomUUID();
    const label = `v${versions.length + 1}`;

    setViewedVersionId(versionId);
    setModelStatus(modelId, "training");
    addTrainingVersion({
      id: versionId, modelId, label, config: fullCfg, status: "running", points: [], startedAt,
      backend: "real",
    });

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
        fullCfg, model.arch, model.purpose,
        (update) => updateTrainingVersion(modelId, versionId, {
          points: update.points, samples: update.samples, layerStats: update.layerStats,
        }),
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
      // Backend unreachable, or it rejected the architecture server-side (the frontend already
      // validates via archValidationError before a model can be saved, but the backend is the
      // final source of truth) - fall back to the simulated curve rather than leaving this
      // version stuck at "running" forever, unless the user already hit Stop while this was
      // still starting.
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
    if (!runningVersion) return;
    const hasDone = versions.some((v) => v.status === "done");
    setModelStatus(modelId, hasDone ? "trained" : "untrained");
    updateTrainingVersion(modelId, runningVersion.id, { status: "stopped" });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "48rem" }}>
      <div className="card">
        <p className="panel-title">Train a model</p>
        <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem", flexWrap: "wrap" }}>
          {picker}
          <PurposeBadge purpose={model.purpose} />
          <StatusBadge status={model.status} />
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

        <p
          className="secondary-text"
          style={{ fontSize: "0.8rem", cursor: "pointer", userSelect: "none", marginBottom: advancedOpen ? "0.5rem" : "0.75rem" }}
          onClick={() => setAdvancedOpen((o) => !o)}
        >
          Advanced {advancedOpen ? "▲" : "▼"}
        </p>
        {advancedOpen && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "0.75rem", marginBottom: "0.75rem" }}>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Learning rate
              <input
                type="number"
                min={0}
                step={0.0001}
                value={cfg.learningRate}
                disabled={isRunning}
                onChange={(e) => setCfg({ ...cfg, learningRate: Number(e.target.value) })}
                style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
              />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Warmup steps
              <input
                type="number"
                min={0}
                value={cfg.warmupSteps}
                disabled={isRunning}
                onChange={(e) => setCfg({ ...cfg, warmupSteps: Number(e.target.value) })}
                style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
              />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Weight decay
              <input
                type="number"
                min={0}
                step={0.01}
                value={cfg.weightDecay}
                disabled={isRunning}
                onChange={(e) => setCfg({ ...cfg, weightDecay: Number(e.target.value) })}
                style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
              />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Grad clip
              <input
                type="number"
                min={0}
                step={0.1}
                value={cfg.gradClip}
                disabled={isRunning}
                onChange={(e) => setCfg({ ...cfg, gradClip: Number(e.target.value) })}
                style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
              />
            </label>
            <p className="muted" style={{ fontSize: "0.74rem", gridColumn: "1 / -1", margin: 0 }}>
              Learning rate warms up linearly for this many steps, then cosine-decays; weight decay
              shrinks weights toward zero each step (regularization); grad clip caps the combined
              gradient norm per step, guarding against an unlucky batch taking an oversized step.
              Only affects real backend training — the simulated curve ignores these.
            </p>
          </div>
        )}

        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button className="primary" onClick={() => void start()} disabled={isRunning}>
            {isRunning ? "Training…" : "Start training"}
          </button>
          <button className="secondary" onClick={stop} disabled={!isRunning}>
            Stop
          </button>
        </div>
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
            {viewed.points.at(-1)?.tokensPerSec != null && (
              <span className="muted" style={{ fontWeight: 400, fontSize: "0.78rem", marginLeft: "0.6rem" }}>
                ~{Math.round(viewed.points.at(-1)!.tokensPerSec!).toLocaleString()} tok/s
              </span>
            )}
          </p>
          <LossChart points={viewed.points} />
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem" }}>
            <strong>Train loss</strong> is cross-entropy on next-token prediction over the training
            sample; <strong>val loss</strong> is the same metric measured on the held-out val split,
            the better signal for whether the model generalizes.{" "}
            {viewed.backend === "real" ? (
              <>This curve is from a real PyTorch pretraining run (<code>mtg_rag/train.py</code>, run id{" "}
                <code>{viewed.runId ?? "pending"}</code>) — not SFT, so it's next-token prediction over the
                raw corpus, not yet fine-tuned for {model.purpose} specifically.</>
            ) : (
              <>This curve is simulated (<code>training/simulate.ts</code>) — the backend was unreachable
                when this run started, so it fell back to a synthetic preview instead of real training.</>
            )}
            {viewed.status === "error" && viewed.error && (
              <><br /><strong>Error:</strong> {viewed.error}</>
            )}
          </p>

          {viewed.backend === "real" && viewed.points.some((p) => p.lr != null) && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "0.75rem", marginTop: "0.75rem" }}>
              <div>
                <p className="muted" style={{ fontSize: "0.74rem", marginBottom: "0.1rem" }}>Learning rate</p>
                <MetricChart points={viewed.points} dataKey="lr" name="lr" color="var(--series-yellow)" />
              </div>
              <div>
                <p className="muted" style={{ fontSize: "0.74rem", marginBottom: "0.1rem" }}>
                  Gradient norm {viewed.config.gradClip != null && `(clip at ${viewed.config.gradClip})`}
                </p>
                <MetricChart points={viewed.points} dataKey="gradNorm" name="grad norm" color="var(--series-red)" />
              </div>
            </div>
          )}
        </div>
      )}

      {viewed && viewed.backend === "real" && (
        <div className="card">
          <p className="panel-title">Live activation diagram</p>
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "-0.3rem", marginBottom: "0.5rem" }}>
            {viewed.layerStats ? (
              <>Each layer tinted by its normalized mean |activation| in the most recent eval pass
                (every eval checkpoint, averaged over several val batches) — not a live view of
                every single training step.</>
            ) : (
              <>Waiting for the first eval checkpoint before any layer has an activation snapshot.</>
            )}
          </p>
          <div style={{ height: "14rem", border: "1px solid var(--border)", borderRadius: "8px", background: "var(--surface-1)" }}>
            <ReactFlow
              key={`${model.id}-${viewed.id}`}
              nodes={diagram.nodes}
              edges={diagram.edges}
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
      )}

      {viewed && viewed.backend === "real" && viewed.samples && viewed.samples.length > 0 && (
        <div className="card">
          <p className="panel-title">Live sample generation</p>
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "-0.3rem", marginBottom: "0.5rem" }}>
            Raw, character-level model output sampled every eval checkpoint — expect gibberish
            early on, word-like fragments later. Not SFT, so it's continuing the raw corpus, not
            answering a question.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem", maxHeight: "14rem", overflow: "auto" }}>
            {[...viewed.samples].reverse().map((s) => (
              <div key={s.step} style={{ background: "var(--surface-2)", borderRadius: "4px", padding: "0.4rem 0.6rem" }}>
                <div className="muted" style={{ fontSize: "0.7rem", marginBottom: "0.15rem" }}>step {s.step}</div>
                <code style={{ fontSize: "0.78rem", whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{s.text}</code>
              </div>
            ))}
          </div>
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
                <th>Duration</th>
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
                    <td className="tabular-nums muted">{formatDuration(v.startedAt, v.finishedAt)}</td>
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
                        onClick={() => removeTrainingVersion(modelId, v.id)}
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

// ========== LoRA adapter training - new: pretrain/sft data config + Start/Pause/Resume/Stop ==========

const LORA_DEFAULTS = { source: "both" as const, sampleSize: 2000, valSplit: 0.1, maxSteps: 200, jsonlPath: "" };

function LoraTrainingPanel({ model, picker }: { model: LoraAdapterModelDef; picker: ReactNode }) {
  const modelId = model.id;
  const setModelStatus = useAppStore((s) => s.setModelStatus);
  const loraRuns = useAppStore((s) => s.loraRuns);
  const addLoraRun = useAppStore((s) => s.addLoraRun);
  const updateLoraRun = useAppStore((s) => s.updateLoraRun);

  const [source, setSource] = useState<"mtg-rules" | "mtg-cards" | "both">(LORA_DEFAULTS.source);
  const [sampleSize, setSampleSize] = useState(LORA_DEFAULTS.sampleSize);
  const [valSplit, setValSplit] = useState(LORA_DEFAULTS.valSplit);
  const [maxSteps, setMaxSteps] = useState(LORA_DEFAULTS.maxSteps);
  const [jsonlPath, setJsonlPath] = useState(LORA_DEFAULTS.jsonlPath);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [lr, setLr] = useState(1e-4);
  const [warmupSteps, setWarmupSteps] = useState(10);
  const [gradClip, setGradClip] = useState(1.0);
  const [viewedRunLocalId, setViewedRunLocalId] = useState<string | null>(null);
  const [testPrompt, setTestPrompt] = useState("");
  const [testOutput, setTestOutput] = useState<string | null>(null);
  const [testError, setTestError] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const handleRef = useRef<RealLoraHandle | null>(null);

  useEffect(() => () => handleRef.current?.cancel(), []);

  const runs = loraRuns[modelId] ?? [];
  const runningRun = runs.find((r) => r.status === "running") ?? null;
  const pausedRun = runs.find((r) => r.status === "paused") ?? null;
  const isRunning = runningRun != null;
  const viewed = runs.find((r) => r.id === viewedRunLocalId) ?? runs.at(-1) ?? null;
  const base = baseModelInfo(model.baseModelId);

  const onUpdate = (localId: string) => (points: TrainingPoint[]) => updateLoraRun(modelId, localId, { points });

  const onDoneFor = (localId: string) => (outcome: "completed" | "paused" | "stopped" | "error", error?: string) => {
    const status = outcome === "completed" ? "done" : outcome;
    updateLoraRun(modelId, localId, { status, error, finishedAt: Date.now() });
    if (status === "paused") setModelStatus(modelId, "paused");
    else if (status === "done") setModelStatus(modelId, "trained");
    else setModelStatus(modelId, model.status === "trained" ? "trained" : "untrained");
  };

  const start = async () => {
    const localId = crypto.randomUUID();
    const label = `v${runs.length + 1}`;
    const startedAt = Date.now();
    const config = {
      mode: model.mode, source, sampleSize: model.mode === "pretrain" ? sampleSize : null, valSplit,
      maxSteps, r: model.loraConfig.r, alpha: model.loraConfig.alpha, dropout: model.loraConfig.dropout,
      learningRate: lr, warmupSteps, gradClip,
    };
    const run: LoraRun = { id: localId, modelId, label, config, status: "running", points: [], startedAt };
    addLoraRun(run);
    setViewedRunLocalId(localId);
    setModelStatus(modelId, "training");

    try {
      const handle = await startRealLora(
        {
          purpose: model.purpose, base_model_id: model.baseModelId, mode: model.mode, source,
          sample_size: model.mode === "pretrain" ? sampleSize : null, val_split: valSplit, max_steps: maxSteps,
          r: model.loraConfig.r, alpha: model.loraConfig.alpha, dropout: model.loraConfig.dropout,
          jsonl_path: model.mode === "sft" ? jsonlPath : null, lr, warmup_steps: warmupSteps, grad_clip: gradClip,
        },
        onUpdate(localId),
        onDoneFor(localId)
      );
      updateLoraRun(modelId, localId, { runId: handle.runId });
      handleRef.current = handle;
    } catch (err) {
      updateLoraRun(modelId, localId, {
        status: "error", error: err instanceof Error ? err.message : String(err), finishedAt: Date.now(),
      });
      setModelStatus(modelId, "untrained");
    }
  };

  const pause = () => handleRef.current?.pause().catch(() => {});
  const stop = () => handleRef.current?.cancel();

  const resume = async (run: LoraRun) => {
    if (!run.runId) return;
    setViewedRunLocalId(run.id);
    setModelStatus(modelId, "training");
    updateLoraRun(modelId, run.id, { status: "running" });
    try {
      const handle = await resumeRealLora(run.runId, onUpdate(run.id), onDoneFor(run.id));
      handleRef.current = handle;
    } catch (err) {
      updateLoraRun(modelId, run.id, { status: "error", error: err instanceof Error ? err.message : String(err) });
      setModelStatus(modelId, "paused");
    }
  };

  const runTest = async () => {
    if (!viewed?.runId || model.status !== "trained") return;
    setTesting(true);
    setTestError(null);
    try {
      const { text } = await generateLora(viewed.runId, testPrompt);
      setTestOutput(text);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : String(err));
    } finally {
      setTesting(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "48rem" }}>
      <div className="card">
        <p className="panel-title">Train a LoRA adapter</p>
        <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem", flexWrap: "wrap" }}>
          {picker}
          <PurposeBadge purpose={model.purpose} />
          <StatusBadge status={model.status} />
        </div>
        <p className="muted" style={{ fontSize: "0.78rem", marginTop: 0 }}>
          Base: <strong>{base?.label ?? model.baseModelId}</strong> ({base?.license ?? "license unknown"}, ~
          {base?.approxVramGb ?? "?"}GB VRAM) · LoRA r={model.loraConfig.r}, alpha={model.loraConfig.alpha}, dropout=
          {model.loraConfig.dropout} · {model.mode === "pretrain" ? "domain-adaptive pretraining" : "instruction SFT"} —
          set when this adapter was designed in the Build Model tab, not editable here.
        </p>

        {model.mode === "pretrain" ? (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.75rem", marginTop: "0.6rem" }}>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Data source
              <select value={source} onChange={(e) => setSource(e.target.value as typeof source)} disabled={isRunning} style={{ display: "block", width: "100%", marginTop: "0.25rem" }}>
                <option value="mtg-rules">mtg-rules</option>
                <option value="mtg-cards">mtg-cards</option>
                <option value="both">both</option>
              </select>
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Sample size
              <input type="number" min={100} step={100} value={sampleSize} disabled={isRunning} onChange={(e) => setSampleSize(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Val split
              <input type="number" min={0} max={0.5} step={0.05} value={valSplit} disabled={isRunning} onChange={(e) => setValSplit(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
            </label>
          </div>
        ) : (
          <div style={{ marginTop: "0.6rem" }}>
            <label className="secondary-text" style={{ fontSize: "0.8rem", display: "block" }}>
              Dataset JSONL path (from a datagen/*.py script)
              <input
                type="text"
                value={jsonlPath}
                disabled={isRunning}
                onChange={(e) => setJsonlPath(e.target.value)}
                placeholder="data/generated/reasoning_cot.jsonl"
                style={{ display: "block", width: "100%", marginTop: "0.25rem" }}
              />
            </label>
            <p className="muted" style={{ fontSize: "0.74rem" }}>
              Instruction-tuned SFT needs a labeled (prompt, completion) dataset - run the relevant
              datagen/*.py script first if this path doesn't exist yet.
            </p>
          </div>
        )}

        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.75rem", marginTop: "0.75rem" }}>
          <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
            Max steps
            <input type="number" min={1} value={maxSteps} disabled={isRunning} onChange={(e) => setMaxSteps(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
          </label>
        </div>

        <p
          className="secondary-text"
          style={{ fontSize: "0.8rem", cursor: "pointer", userSelect: "none", marginTop: "0.75rem", marginBottom: advancedOpen ? "0.5rem" : "0.75rem" }}
          onClick={() => setAdvancedOpen((o) => !o)}
        >
          Advanced {advancedOpen ? "▲" : "▼"}
        </p>
        {advancedOpen && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "0.75rem", marginBottom: "0.75rem" }}>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Learning rate
              <input type="number" min={0} step={0.00001} value={lr} disabled={isRunning} onChange={(e) => setLr(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Warmup steps
              <input type="number" min={0} value={warmupSteps} disabled={isRunning} onChange={(e) => setWarmupSteps(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
            </label>
            <label className="secondary-text" style={{ fontSize: "0.8rem" }}>
              Grad clip
              <input type="number" min={0} step={0.1} value={gradClip} disabled={isRunning} onChange={(e) => setGradClip(Number(e.target.value))} style={{ display: "block", width: "100%", marginTop: "0.25rem" }} />
            </label>
          </div>
        )}

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button className="primary" onClick={() => void start()} disabled={isRunning || pausedRun != null}>
            {isRunning ? "Training…" : "Start training"}
          </button>
          <button className="secondary" onClick={pause} disabled={!isRunning}>
            Pause
          </button>
          <button className="secondary" onClick={stop} disabled={!isRunning}>
            Stop
          </button>
          {pausedRun && (
            <button className="secondary" onClick={() => void resume(pausedRun)}>
              Resume {pausedRun.label}
            </button>
          )}
        </div>
        <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem" }}>
          Only the base model's new MTG-symbol embedding rows and the LoRA matrices train - every
          pretrained weight in {base?.label ?? model.baseModelId} stays frozen.
        </p>
      </div>

      {viewed && viewed.points.length > 0 && (
        <div className="card">
          <p className="panel-title">
            {viewed.label} loss {viewed.status === "running" ? `(step ${viewed.points.at(-1)?.step})` : `— ${viewed.status}`}
          </p>
          <LossChart points={viewed.points} />
          {viewed.points.some((p) => p.lr != null) && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: "0.75rem", marginTop: "0.75rem" }}>
              <div>
                <p className="muted" style={{ fontSize: "0.74rem", marginBottom: "0.1rem" }}>Learning rate</p>
                <MetricChart points={viewed.points} dataKey="lr" name="lr" color="var(--series-yellow)" />
              </div>
              <div>
                <p className="muted" style={{ fontSize: "0.74rem", marginBottom: "0.1rem" }}>Gradient norm</p>
                <MetricChart points={viewed.points} dataKey="gradNorm" name="grad norm" color="var(--series-red)" />
              </div>
            </div>
          )}
          {viewed.status === "error" && viewed.error && (
            <p className="muted" style={{ fontSize: "0.76rem" }}><strong>Error:</strong> {viewed.error}</p>
          )}
        </div>
      )}

      {model.status === "trained" && viewed?.runId && (
        <div className="card">
          <p className="panel-title">Test generation</p>
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "-0.3rem" }}>
            First call loads the base model if it isn't already resident - can take a while the
            first time per base model.
          </p>
          <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.5rem" }}>
            <input
              type="text"
              value={testPrompt}
              onChange={(e) => setTestPrompt(e.target.value)}
              placeholder="Ask something..."
              style={{ flex: 1 }}
            />
            <button className="primary" onClick={() => void runTest()} disabled={testing || !testPrompt.trim()}>
              {testing ? "Generating…" : "Generate"}
            </button>
          </div>
          {testError && <div className="error-banner" style={{ marginTop: "0.5rem" }}>{testError}</div>}
          {testOutput && (
            <div style={{ background: "var(--surface-2)", borderRadius: "4px", padding: "0.5rem 0.7rem", marginTop: "0.5rem" }}>
              <code style={{ fontSize: "0.82rem", whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{testOutput}</code>
            </div>
          )}
        </div>
      )}

      {runs.length > 0 && (
        <div className="card">
          <p className="panel-title">Runs ({runs.length})</p>
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Steps</th>
                <th>Status</th>
                <th>Duration</th>
                <th>Final loss</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {[...runs].reverse().map((r) => {
                const last = r.points.at(-1);
                return (
                  <tr key={r.id}>
                    <td style={{ fontWeight: 600 }}>{r.label}</td>
                    <td className="muted">{r.config.maxSteps}</td>
                    <td className="secondary-text">{r.status}</td>
                    <td className="tabular-nums muted">{formatDuration(r.startedAt, r.finishedAt)}</td>
                    <td className="tabular-nums muted">{last ? `${last.loss} / ${last.valLoss ?? "—"}` : "—"}</td>
                    <td>
                      <button className="secondary" onClick={() => setViewedRunLocalId(r.id)}>
                        View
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
