import { useEffect, useRef, useState } from "react";
import { useAppStore } from "../store";
import { ApiError, browseCards, generateCard, getSftStatus, startSft, stopSft } from "../api";
import LossChart from "../charts/LossChart";
import type { GeneratedCard, TrainingPoint } from "../types";

const POLL_MS = 600;
const CARD_TYPES = ["Creature", "Instant", "Sorcery", "Artifact", "Enchantment", "Planeswalker", "Land", "Battle"];
const COLORS = ["W", "U", "B", "R", "G"];

export default function CardGeneratorTab() {
  const models = useAppStore((s) => s.models).filter((m) => m.purpose === "card_generation");
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const [modelId, setModelId] = useState<string | null>(models[0]?.id ?? null);
  const versions = modelId ? trainingVersions[modelId] ?? [] : [];
  const pretrainVersions = versions.filter((v) => v.status === "done" && v.backend === "real" && v.runId);

  const [parentRunId, setParentRunId] = useState<string | null>(null);
  const effectiveParent = parentRunId ?? pretrainVersions[0]?.runId ?? null;

  // ---------- fine-tune (SFT) ----------
  const [sampleSize, setSampleSize] = useState(2000);
  const [batchSize, setBatchSize] = useState(16);
  const [valSplit, setValSplit] = useState(0.1);
  const [maxSteps, setMaxSteps] = useState(200);
  const [sftRunId, setSftRunId] = useState<string | null>(null);
  const [sftStatus, setSftStatus] = useState<string | null>(null);
  const [sftError, setSftError] = useState<string | null>(null);
  const [sftPoints, setSftPoints] = useState<TrainingPoint[]>([]);
  const cancelledRef = useRef(false);

  useEffect(() => () => {
    cancelledRef.current = true;
  }, []);

  const fineTune = async () => {
    if (!effectiveParent) return;
    setSftError(null);
    setSftPoints([]);
    cancelledRef.current = false;
    try {
      const { run_id } = await startSft({
        parent_run_id: effectiveParent, sample_size: sampleSize, batch_size: batchSize,
        val_split: valSplit, max_steps: maxSteps,
      });
      setSftRunId(run_id);
      setSftStatus("running");
      const poll = async () => {
        if (cancelledRef.current) return;
        try {
          const status = await getSftStatus(run_id);
          if (cancelledRef.current) return;
          setSftPoints(status.points.map((p) => ({ step: p.step, loss: p.loss, valLoss: p.valLoss })));
          setSftStatus(status.status);
          if (status.status === "running") setTimeout(poll, POLL_MS);
          else if (status.status === "error") setSftError(status.error ?? "unknown error");
        } catch (e) {
          if (!cancelledRef.current) {
            setSftStatus("error");
            setSftError(e instanceof ApiError ? e.message : String(e));
          }
        }
      };
      setTimeout(poll, POLL_MS);
    } catch (e) {
      setSftError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const stopFineTune = () => {
    if (sftRunId) stopSft(sftRunId).catch(() => {});
  };

  // ---------- generate ----------
  const [manaCost, setManaCost] = useState("{2}{W}");
  const [typeChoice, setTypeChoice] = useState("Creature");
  const [subtype, setSubtype] = useState("");
  const [colors, setColors] = useState<string[]>(["W"]);
  const [keywordOptions, setKeywordOptions] = useState<string[]>([]);
  const [keywords, setKeywords] = useState<string[]>([]);
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [result, setResult] = useState<GeneratedCard | null>(null);

  useEffect(() => {
    browseCards({ page_size: 1 })
      .then((r) => setKeywordOptions(r.facets.keywords.map((b) => b.value)))
      .catch(() => {});
  }, []);

  const toggle = (list: string[], value: string, setter: (v: string[]) => void) =>
    setter(list.includes(value) ? list.filter((v) => v !== value) : [...list, value]);

  const generate = async () => {
    if (!sftRunId) return;
    setGenerating(true);
    setGenError(null);
    try {
      const typeLine = subtype.trim() ? `${typeChoice} — ${subtype.trim()}` : typeChoice;
      setResult(await generateCard(sftRunId, { mana_cost: manaCost, type_line: typeLine, colors, keywords }));
    } catch (e) {
      setGenError(e instanceof ApiError ? e.message : String(e));
      setResult(null);
    } finally {
      setGenerating(false);
    }
  };

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No card-generation models yet</p>
        <p className="secondary-text">
          Build one in the Build Model tab with purpose "Card generation," then pretrain it in
          the Training tab — this tab fine-tunes a completed pretrain run for card generation and
          lets you test it.
        </p>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "48rem" }}>
      <div className="card">
        <p className="panel-title">1. Pick a model and fine-tune it</p>
        <p className="muted" style={{ fontSize: "0.82rem", marginTop: "-0.4rem" }}>
          Starts from one of this model's completed pretrain runs and fine-tunes it (SFT) on
          (attributes → card text) pairs mined directly from the existing card corpus — no hand
          labeling needed, every card is already a labeled example of this shape.
        </p>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
          <select value={modelId ?? ""} onChange={(e) => setModelId(e.target.value)}>
            {models.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
          <select value={effectiveParent ?? ""} onChange={(e) => setParentRunId(e.target.value)} disabled={pretrainVersions.length === 0}>
            {pretrainVersions.length === 0 && <option value="">no completed pretrain runs</option>}
            {pretrainVersions.map((v) => (
              <option key={v.runId} value={v.runId}>
                {v.label} ({v.runId})
              </option>
            ))}
          </select>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "0.6rem", marginBottom: "0.75rem" }}>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Sample size
            <input type="number" min={20} value={sampleSize} onChange={(e) => setSampleSize(Number(e.target.value))} style={{ display: "block", width: "100%" }} />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Batch size
            <input type="number" min={1} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} style={{ display: "block", width: "100%" }} />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Val split
            <input type="number" min={0} max={0.5} step={0.05} value={valSplit} onChange={(e) => setValSplit(Number(e.target.value))} style={{ display: "block", width: "100%" }} />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Steps
            <input type="number" min={10} value={maxSteps} onChange={(e) => setMaxSteps(Number(e.target.value))} style={{ display: "block", width: "100%" }} />
          </label>
        </div>
        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button className="primary" onClick={fineTune} disabled={!effectiveParent || sftStatus === "running"}>
            {sftStatus === "running" ? "Fine-tuning…" : "Fine-tune"}
          </button>
          <button className="secondary" onClick={stopFineTune} disabled={sftStatus !== "running"}>
            Stop
          </button>
          {sftStatus && <span className="muted" style={{ fontSize: "0.82rem", alignSelf: "center" }}>status: {sftStatus}</span>}
        </div>
        {sftError && <div className="error-banner" style={{ marginTop: "0.6rem" }}>{sftError}</div>}
        {sftPoints.length > 0 && (
          <div style={{ marginTop: "0.75rem" }}>
            <LossChart points={sftPoints} />
          </div>
        )}
      </div>

      <div className="card" style={{ opacity: sftStatus === "completed" ? 1 : 0.5 }}>
        <p className="panel-title">2. Generate a card</p>
        {sftStatus !== "completed" && (
          <p className="muted" style={{ fontSize: "0.82rem", marginTop: "-0.4rem" }}>
            Fine-tune a model above first (status must reach "completed").
          </p>
        )}
        <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", marginBottom: "0.75rem" }}>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Mana cost
            <input type="text" value={manaCost} onChange={(e) => setManaCost(e.target.value)} placeholder="{2}{W}" style={{ display: "block", width: "7rem" }} />
          </label>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Type
            <select value={typeChoice} onChange={(e) => setTypeChoice(e.target.value)} style={{ display: "block" }}>
              {CARD_TYPES.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>
          <label className="secondary-text" style={{ fontSize: "0.78rem" }}>
            Subtype
            <input type="text" value={subtype} onChange={(e) => setSubtype(e.target.value)} placeholder="Human Cleric" style={{ display: "block", width: "9rem" }} />
          </label>
        </div>
        <div style={{ display: "flex", gap: "0.4rem", marginBottom: "0.5rem" }}>
          {COLORS.map((c) => (
            <label key={c} className="secondary-text" style={{ display: "flex", alignItems: "center", gap: "0.2rem", fontSize: "0.82rem" }}>
              <input type="checkbox" checked={colors.includes(c)} onChange={() => toggle(colors, c, setColors)} />
              {c}
            </label>
          ))}
        </div>
        {keywordOptions.length > 0 && (
          <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap", marginBottom: "0.75rem", maxHeight: "4.5rem", overflow: "auto" }}>
            {keywordOptions.map((k) => (
              <label key={k} className="secondary-text" style={{ display: "flex", alignItems: "center", gap: "0.2rem", fontSize: "0.76rem" }}>
                <input type="checkbox" checked={keywords.includes(k)} onChange={() => toggle(keywords, k, setKeywords)} />
                {k}
              </label>
            ))}
          </div>
        )}
        <button className="primary" onClick={generate} disabled={sftStatus !== "completed" || generating}>
          {generating ? "Generating…" : "Generate"}
        </button>
        {genError && <div className="error-banner" style={{ marginTop: "0.6rem" }}>{genError}</div>}
        {result && (
          <div className="card" style={{ marginTop: "0.75rem", background: "var(--surface-2)" }}>
            <p style={{ fontWeight: 700, margin: "0 0 0.2rem" }}>{result.name}</p>
            <p className="muted" style={{ margin: "0 0 0.5rem", fontSize: "0.82rem" }}>
              {manaCost} — {typeChoice}
              {subtype.trim() ? ` — ${subtype.trim()}` : ""}
            </p>
            <p className="secondary-text" style={{ whiteSpace: "pre-wrap", margin: 0 }}>{result.oracle_text}</p>
          </div>
        )}
      </div>
    </div>
  );
}
