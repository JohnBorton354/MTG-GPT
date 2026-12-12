import { useState } from "react";
import { useAppStore } from "../store";
import { BENCHMARKS } from "../data/benchmarks";
import { PURPOSES, type Purpose, type TrainingVersion } from "../types";
import { searchCards, searchRules, ApiError } from "../api";
import ScoreBarChart, { type ScoreDatum } from "../charts/ScoreBarChart";
import { hashToUnit } from "../utils/hash";
import type { BenchmarkItem } from "../types";

async function scoreAlgorithm(purpose: Purpose, items: BenchmarkItem[]): Promise<number> {
  let correct = 0;
  for (const item of items) {
    const res = purpose === "rules_lookup" ? await searchRules(item.prompt) : await searchCards(item.prompt);
    const haystack = JSON.stringify(res).toLowerCase();
    if (haystack.includes(item.expected.toLowerCase().slice(0, 24))) correct += 1;
  }
  return correct / items.length;
}

/** Deterministic "simulated" score for a trained version - NOT a real measurement (no trained
 * model exists yet, PLAN.md Phase 2). Ties the placeholder to the version's own config so
 * different training strategies visibly produce different (fake) scores, instead of every
 * version of a model scoring identically. */
function simulatedVersionScore(version: TrainingVersion, purpose: Purpose): number {
  const { epochs, sampleSize, sourceIndex } = version.config;
  const base = 0.4 + hashToUnit(version.id + purpose) * 0.3;
  const epochBonus = Math.min(epochs, 10) * 0.012; // diminishing returns, caps ~0.12
  const sampleBonus = Math.min(sampleSize / 20000, 1) * 0.08; // more data helps, caps ~0.08
  const sourceBonus = sourceIndex === "both" ? 0.03 : 0;
  return Math.min(0.97, base + epochBonus + sampleBonus + sourceBonus);
}

export default function CompareTab() {
  const models = useAppStore((s) => s.models);
  const trainingVersions = useAppStore((s) => s.trainingVersions);
  const [purpose, setPurpose] = useState<Purpose>("rules_lookup");
  const [results, setResults] = useState<ScoreDatum[] | null>(null);
  const [running, setRunning] = useState(false);
  const [note, setNote] = useState<string | null>(null);

  const items = BENCHMARKS[purpose];
  const candidateModels = models.filter((m) => m.purpose === purpose);
  const isAlgorithm = purpose === "card_info" || purpose === "rules_lookup" || purpose === "card_rulings";

  const run = async () => {
    setRunning(true);
    setNote(null);
    const out: ScoreDatum[] = [];
    let fellBack = false;
    for (const m of candidateModels) {
      if (isAlgorithm) {
        try {
          const score = await scoreAlgorithm(purpose, items);
          out.push({ name: m.name, score, simulated: false });
          continue;
        } catch (e) {
          fellBack = fellBack || e instanceof ApiError;
        }
      } else {
        // Self-trained purpose: one bar per trained version of this model, so differing training
        // strategies (epochs, data source, sample size) are directly comparable, not just
        // differing architectures.
        const done = (trainingVersions[m.id] ?? []).filter((v) => v.status === "done");
        if (done.length > 0) {
          for (const v of done) {
            out.push({ name: `${m.name} ${v.label}`, score: simulatedVersionScore(v, purpose), simulated: true });
          }
          continue;
        }
        out.push({ name: `${m.name} (untrained)`, score: 0.4, simulated: true });
        continue;
      }
      // algorithm eval that couldn't reach the backend: deterministic placeholder
      out.push({ name: m.name, score: 0.45 + hashToUnit(m.id + purpose) * 0.4, simulated: true });
    }
    setResults(out);
    if (fellBack) setNote("Backend unreachable for at least one model — those scores are simulated placeholders.");
    else if (!isAlgorithm)
      setNote(
        "No real trained model exists yet — each bar is one trained version, scored with a simulated placeholder tied to its training config (PLAN.md Phase 2). Train the same model again with different settings in the Training tab to add more bars."
      );
    setRunning(false);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "56rem" }}>
      <div className="card">
        <p className="panel-title">Benchmark by model purpose</p>
        <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", marginBottom: "0.75rem" }}>
          <select
            value={purpose}
            onChange={(e) => {
              setPurpose(e.target.value as Purpose);
              setResults(null);
              setNote(null);
            }}
          >
            {PURPOSES.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          <span className="muted" style={{ fontSize: "0.82rem" }}>
            {items.length} seed prompts (target 100–200 per purpose; see PLAN.md).
          </span>
          <button className="primary" disabled={running || candidateModels.length === 0} onClick={run} style={{ marginLeft: "auto" }}>
            {running ? "Running…" : "Run comparison"}
          </button>
        </div>
        {candidateModels.length === 0 && (
          <p className="muted" style={{ fontSize: "0.82rem" }}>
            No models with this purpose yet — build one in the Build Model tab.
          </p>
        )}
      </div>

      {results && (
        <div className="card">
          <p className="panel-title">Scores</p>
          {note && <p className="muted" style={{ fontSize: "0.8rem", marginTop: "-0.4rem" }}>{note}</p>}
          <ScoreBarChart data={results} />
        </div>
      )}

      <div className="card">
        <p className="panel-title">Benchmark prompts</p>
        <table>
          <thead>
            <tr>
              <th>Category</th>
              <th>Prompt</th>
              <th>Expected</th>
            </tr>
          </thead>
          <tbody>
            {items.map((it) => (
              <tr key={it.id}>
                <td className="muted">{it.category}</td>
                <td>{it.prompt}</td>
                <td className="secondary-text">{it.expected}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
