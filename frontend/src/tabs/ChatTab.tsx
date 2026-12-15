import { useEffect, useMemo, useState } from "react";
import { useAppStore } from "../store";
import { ApiError, generateCard, listRuns, searchCards, searchRules } from "../api";
import { PURPOSES, purposeInfo, type Purpose } from "../types";
import { StatusBadge } from "../components/Badges";

async function respond(purpose: Purpose, modelName: string, text: string): Promise<string> {
  try {
    if (purpose === "card_generation") {
      // Chat only supports "generate me *a* card" today, not parsing prose into structured
      // attributes (mana cost / type / colors / keywords) - the Generate tab is where
      // attribute-targeted requests belong. Finds the latest completed SFT run for this
      // purpose rather than tracking a run id on the model itself.
      const { runs } = await listRuns("gen-sft", "card_generation");
      const completed = runs.filter((r) => r.status === "completed");
      if (completed.length === 0) {
        return `[${modelName}] No fine-tuned card-generation run yet — fine-tune one in the Generate tab first.`;
      }
      const card = await generateCard(completed[completed.length - 1].run_id, {});
      return `[[${card.name}]]\n${card.oracle_text}\n\n(generated from blank attributes — see the Generate tab to specify cost/type/colors/keywords: "${text}")`;
    }
    if (purpose === "rules_lookup") {
      const res = await searchRules(text);
      if (res.results.length === 0) return `[${modelName}] No matching rules found.`;
      return res.results
        .slice(0, 3)
        .map((r) => {
          const full = String(r.text ?? "");
          const body = full.length > 220 ? `${full.slice(0, 220)}…` : full;
          return `[${r.rule_id ?? r.title}] ${body}`;
        })
        .join("\n\n");
    }
    if (purpose === "card_info") {
      const res = await searchCards(text);
      const card = res.exact ?? res.results[0];
      if (!card) return `[${modelName}] No matching card found.`;
      return `[[${card.name}]] ${card.mana_cost ?? ""} — ${card.type_line ?? ""}\nLegal in: ${(card.legal_formats as string[] | undefined)?.join(", ") || "—"}`;
    }
    if (purpose === "card_rulings") {
      const res = await searchCards(text);
      const card = res.exact ?? res.results[0];
      if (!card) return `[${modelName}] No matching card found.`;
      const rulings = (card.rulings as string[] | undefined) ?? [];
      return rulings.length
        ? `[[${card.name}]] rulings:\n` + rulings.slice(0, 4).map((r) => `- ${r}`).join("\n")
        : `[[${card.name}]] has no rulings on file.`;
    }
  } catch (e) {
    const msg = e instanceof ApiError ? e.message : String(e);
    return `[${modelName}] ${msg}`;
  }
  // game_state / deck_building: no trained self-trained model yet (PLAN.md Phase 2)
  return (
    `[${modelName}] Stub response — ${purposeInfo(purpose).description} ` +
    "No hosted LLM is ever called for this; once Training produces a checkpoint for a " +
    "self-trained local model, this tab calls it instead of returning this placeholder."
  );
}

interface LocalMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
}

export default function ChatTab() {
  const models = useAppStore((s) => s.models);
  const [topic, setTopic] = useState<"all" | Purpose>("all");
  const filtered = useMemo(
    () => (topic === "all" ? models : models.filter((m) => m.purpose === topic)),
    [models, topic]
  );
  const [modelId, setModelId] = useState<string | null>(filtered[0]?.id ?? null);
  const [messages, setMessages] = useState<LocalMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);

  useEffect(() => {
    if (!filtered.find((m) => m.id === modelId)) setModelId(filtered[0]?.id ?? null);
  }, [filtered, modelId]);

  const model = models.find((m) => m.id === modelId) ?? null;

  const send = async () => {
    if (!input.trim() || !model || sending) return;
    const userMsg: LocalMessage = { id: crypto.randomUUID(), role: "user", text: input.trim() };
    setMessages((m) => [...m, userMsg]);
    setInput("");
    setSending(true);
    const text = await respond(model.purpose, model.name, userMsg.text);
    setMessages((m) => [...m, { id: crypto.randomUUID(), role: "assistant", text }]);
    setSending(false);
  };

  if (models.length === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">No models yet</p>
        <p className="secondary-text">Design and save one in the Build Model tab first.</p>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem", maxWidth: "48rem", height: "100%" }}>
      <div className="card" style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
        <label className="secondary-text" style={{ fontSize: "0.82rem" }}>
          Topic{" "}
          <select value={topic} onChange={(e) => setTopic(e.target.value as "all" | Purpose)}>
            <option value="all">All topics</option>
            {PURPOSES.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </label>
        <label className="secondary-text" style={{ fontSize: "0.82rem" }}>
          Model{" "}
          <select value={modelId ?? ""} onChange={(e) => setModelId(e.target.value)}>
            {filtered.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name}
              </option>
            ))}
          </select>
        </label>
        {model && <StatusBadge status={model.status} />}
        {model && model.status !== "trained" && (
          <span className="muted" style={{ fontSize: "0.78rem" }}>
            Untrained — responses are still the retrieval/stub path above.
          </span>
        )}
      </div>

      <div className="card" style={{ flex: 1, overflow: "auto", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
        {messages.length === 0 && <p className="muted">No messages yet — ask something below.</p>}
        {messages.map((m) => (
          <div
            key={m.id}
            style={{
              alignSelf: m.role === "user" ? "flex-end" : "flex-start",
              background: m.role === "user" ? "var(--series-blue)" : "var(--surface-2)",
              color: m.role === "user" ? "white" : "var(--text-primary)",
              border: m.role === "user" ? "none" : "1px solid var(--border)",
              borderRadius: "8px",
              padding: "0.5rem 0.75rem",
              maxWidth: "80%",
              whiteSpace: "pre-wrap",
              fontSize: "0.85rem",
            }}
          >
            {m.text}
          </div>
        ))}
      </div>

      <div style={{ display: "flex", gap: "0.5rem" }}>
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder={model ? `Ask ${model.name}...` : "Pick a model first"}
          disabled={!model}
          style={{ flex: 1 }}
        />
        <button className="primary" onClick={send} disabled={!model || sending || !input.trim()}>
          Send
        </button>
      </div>
    </div>
  );
}
