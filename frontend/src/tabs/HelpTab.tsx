import { ARCH_PRESETS, DATA_SOURCES, LAYER_KINDS, PURPOSES, type PresetId } from "../types";
import { PurposeBadge } from "../components/Badges";

export default function HelpTab() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "56rem" }}>
      <div className="card">
        <p className="panel-title">How this workbench fits together</p>
        <p className="secondary-text" style={{ fontSize: "0.88rem" }}>
          A query first goes through a <strong>router</strong> that classifies it into one of 5
          routes (try it on the Data tab). Three routes are pure retrieval <em>algorithms</em> —
          no model, just a deterministic lookup. Two are <em>self-trained</em> purposes, answered
          by a small model you design yourself on the Build Model tab, train on the Training tab,
          and talk to on the Chat tab. There is no hosted LLM anywhere in this app, not even as a
          fallback — see the project's <code>CLAUDE.md</code>.
        </p>
      </div>

      <div className="card">
        <p className="panel-title">The 5 query routes</p>
        <table>
          <thead>
            <tr>
              <th>Route</th>
              <th>Kind</th>
              <th>What it does</th>
            </tr>
          </thead>
          <tbody>
            {PURPOSES.map((p) => (
              <tr key={p.id}>
                <td>
                  <PurposeBadge purpose={p.id} />
                </td>
                <td className="muted">{p.kind === "algorithm" ? "Algorithm (no model)" : "Self-trained model"}</td>
                <td className="secondary-text">{p.description}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <p className="panel-title">Hidden-layer types (Build Model tab)</p>
        <p className="muted" style={{ fontSize: "0.82rem", marginTop: "-0.4rem" }}>
          A model is a sequence of layer blocks you choose and order yourself — not every layer
          has to be the same kind.
        </p>
        <table>
          <thead>
            <tr>
              <th>Layer</th>
              <th>What it does</th>
            </tr>
          </thead>
          <tbody>
            {LAYER_KINDS.map((k) => (
              <tr key={k.id}>
                <td style={{ fontWeight: 600, color: k.color }}>{k.label}</td>
                <td className="secondary-text">{k.description}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <p className="panel-title">Architecture presets</p>
        <table>
          <thead>
            <tr>
              <th>Preset</th>
              <th>Shape</th>
            </tr>
          </thead>
          <tbody>
            {(Object.keys(ARCH_PRESETS) as PresetId[]).map((id) => (
              <tr key={id}>
                <td style={{ fontWeight: 600 }}>{ARCH_PRESETS[id].label}</td>
                <td className="secondary-text">{ARCH_PRESETS[id].description}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card">
        <p className="panel-title">Training data, epochs &amp; loss (Training tab)</p>
        <table>
          <thead>
            <tr>
              <th>Data source</th>
              <th>What it is</th>
              <th>Trains</th>
            </tr>
          </thead>
          <tbody>
            {DATA_SOURCES.map((d) => (
              <tr key={d.id}>
                <td style={{ fontWeight: 600 }}>{d.label}</td>
                <td className="secondary-text">{d.plainEnglish}</td>
                <td style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap" }}>
                  {d.usedForTraining.map((p) => (
                    <PurposeBadge key={p} purpose={p} />
                  ))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="secondary-text" style={{ fontSize: "0.85rem" }}>
          <strong>Epoch:</strong> one full pass over the sampled training set. More epochs
          generally lower loss until the model overfits — watch for val loss rising while train
          loss keeps falling. <strong>Loss</strong> is cross-entropy on next-token prediction:
          train loss is measured on the data trained on, val loss on a held-out slice the model
          never sees during training — val loss is the better signal for real generalization.
        </p>
      </div>

      <div className="card">
        <p className="panel-title">What's real vs. simulated right now</p>
        <ul className="secondary-text" style={{ fontSize: "0.85rem", margin: 0, paddingLeft: "1.1rem" }}>
          <li>Card/rule search and the router's query classification are real, hitting the live Elasticsearch-backed API (Data tab).</li>
          <li>The router itself is a heuristic stub over keyword extraction, not a trained classifier yet.</li>
          <li>For nano/small/medium/large architectures, Training tab loss curves come from a real PyTorch pretraining run (<code>mtg_rag/train.py</code>, via <code>/api/train</code> or <code>python -m mtg_rag train</code>) — custom/hybrid architectures still fall back to a synthetic simulation since no backend architecture exists for them. Either way it's pretraining only (next-token prediction over the raw corpus), not a purpose-specific fine-tuned model — SFT needs a labeled dataset that doesn't exist yet. Compare tab scores for self-trained purposes are still deterministic placeholders tied to each version's training config, not real measurements.</li>
          <li>Deck legality checks (Commander-only for now) are real, deterministic rule checks — not a model.</li>
        </ul>
        <p className="muted" style={{ fontSize: "0.8rem" }}>
          See PLAN.md's Phase 2 for SFT and the trained classifier, both still pending.
        </p>
      </div>
    </div>
  );
}
