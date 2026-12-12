import { Fragment, useState } from "react";
import { ApiError, classifyQuery, searchCards, searchRules, type ClassifyResult } from "../api";
import ConfidenceBars from "../components/ConfidenceBars";
import { SAMPLE_CARDS, SAMPLE_RULES } from "../data/sampleData";
import { PurposeBadge } from "../components/Badges";
import { dataSourceInfo } from "../types";

function useAsync<T>() {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const run = async (fn: () => Promise<T>) => {
    setLoading(true);
    setError(null);
    try {
      setData(await fn());
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
      setData(null);
    } finally {
      setLoading(false);
    }
  };
  return { data, error, loading, run };
}

function DataUsageNote({ source }: { source: "mtg-rules" | "mtg-cards" }) {
  const info = dataSourceInfo(source);
  return (
    <p className="muted" style={{ fontSize: "0.78rem", display: "flex", gap: "0.4rem", alignItems: "center", flexWrap: "wrap" }}>
      Also used to train:
      {info.usedForTraining.map((p) => (
        <PurposeBadge key={p} purpose={p} />
      ))}
    </p>
  );
}

function RouterWidget() {
  const [query, setQuery] = useState("What rule defines trample?");
  const { data, error, loading, run } = useAsync<ClassifyResult>();

  return (
    <section className="card">
      <p className="panel-title">Try the router</p>
      <p className="muted" style={{ fontSize: "0.82rem", marginTop: "-0.4rem" }}>
        Scores a query against all 5 routes. Currently a heuristic stub over{" "}
        <code>hints.extract</code> — see PLAN.md Phase 2 for the trained classifier.
      </p>
      <div style={{ display: "flex", gap: "0.5rem", margin: "0.75rem 0" }}>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          style={{ flex: 1 }}
          placeholder="Ask a rules, card, or deck-building question..."
        />
        <button className="primary" disabled={loading} onClick={() => run(() => classifyQuery(query))}>
          Classify
        </button>
      </div>
      {error && <div className="error-banner">{error}</div>}
      {data && <ConfidenceBars scores={data.scores} winner={data.route} />}
    </section>
  );
}

function CardLookup() {
  const [name, setName] = useState("Sol Ring");
  const [rulingFilter, setRulingFilter] = useState("");
  const [expanded, setExpanded] = useState<number | null>(null);
  const { data, error, loading, run } = useAsync<Awaited<ReturnType<typeof searchCards>>>();
  const fallback = error
    ? SAMPLE_CARDS.filter((c) => c.name.toLowerCase().includes(name.toLowerCase()))
    : [];

  const rows = (data ? [data.exact, ...data.results].filter(Boolean) : fallback) as Record<string, unknown>[];
  const filtered = rulingFilter.trim()
    ? rows.filter((c) =>
        ((c.rulings as string[] | undefined) ?? []).some((r) => r.toLowerCase().includes(rulingFilter.toLowerCase()))
      )
    : rows;

  return (
    <section className="card">
      <p className="panel-title">Card info &amp; legality (Algorithm 1)</p>
      <DataUsageNote source="mtg-cards" />
      <div style={{ display: "flex", gap: "0.5rem", margin: "0.75rem 0" }}>
        <input type="text" value={name} onChange={(e) => setName(e.target.value)} style={{ flex: 1 }} placeholder="Card name" />
        <button className="primary" disabled={loading} onClick={() => run(() => searchCards(name))}>
          Search
        </button>
        <input
          type="text"
          value={rulingFilter}
          onChange={(e) => setRulingFilter(e.target.value)}
          style={{ flex: 1 }}
          placeholder="Filter by ruling text..."
        />
      </div>
      {error && (
        <div className="error-banner" style={{ marginBottom: "0.75rem" }}>
          {error} — showing bundled sample data instead.
        </div>
      )}
      <table>
        <thead>
          <tr>
            <th>Name</th>
            <th>Mana cost</th>
            <th>Type</th>
            <th>Legal in</th>
            <th>Rulings</th>
          </tr>
        </thead>
        <tbody>
          {filtered.map((card, i) => {
            const rulings = (card.rulings as string[] | undefined) ?? [];
            const isOpen = expanded === i;
            return (
              <Fragment key={i}>
                <tr onClick={() => setExpanded(isOpen ? null : i)} style={{ cursor: "pointer" }}>
                  <td>{String(card.name)}</td>
                  <td className="tabular-nums">{String(card.mana_cost ?? "")}</td>
                  <td>{String(card.type_line ?? "")}</td>
                  <td className="muted">{(card.legal_formats as string[] | undefined)?.join(", ")}</td>
                  <td className="muted">{rulings.length > 0 ? `${rulings.length} ${isOpen ? "▲" : "▼"}` : "—"}</td>
                </tr>
                {isOpen && (
                  <tr>
                    <td colSpan={5} className="secondary-text" style={{ background: "var(--surface-2)" }}>
                      {card.oracle_text ? <p style={{ marginTop: 0 }}>{String(card.oracle_text)}</p> : null}
                      {rulings.length > 0 ? (
                        <ul style={{ margin: 0, paddingLeft: "1.1rem" }}>
                          {rulings.map((r, j) => (
                            <li key={j}>{r}</li>
                          ))}
                        </ul>
                      ) : (
                        <span className="muted">No rulings on file.</span>
                      )}
                    </td>
                  </tr>
                )}
              </Fragment>
            );
          })}
          {filtered.length === 0 && (
            <tr>
              <td colSpan={5} className="muted">
                {data || error ? "No results match this ruling filter." : "No search yet."}
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
}

function RuleLookup() {
  const [query, setQuery] = useState("trample over planeswalkers");
  const [expanded, setExpanded] = useState<number | null>(null);
  const { data, error, loading, run } = useAsync<Awaited<ReturnType<typeof searchRules>>>();
  const fallback = error
    ? SAMPLE_RULES.filter(
        (r) => r.title.toLowerCase().includes(query.toLowerCase()) || r.text.toLowerCase().includes(query.toLowerCase())
      )
    : [];

  return (
    <section className="card">
      <p className="panel-title">Official rule lookup (Algorithm 2)</p>
      <DataUsageNote source="mtg-rules" />
      <div style={{ display: "flex", gap: "0.5rem", margin: "0.75rem 0" }}>
        <input type="text" value={query} onChange={(e) => setQuery(e.target.value)} style={{ flex: 1 }} />
        <button className="primary" disabled={loading} onClick={() => run(() => searchRules(query))}>
          Search
        </button>
      </div>
      {error && (
        <div className="error-banner" style={{ marginBottom: "0.75rem" }}>
          {error} — showing bundled sample data instead.
        </div>
      )}
      <table>
        <thead>
          <tr>
            <th>Rule</th>
            <th>Title</th>
            <th>Text</th>
          </tr>
        </thead>
        <tbody>
          {(data ? data.results : fallback).map((r, i) => {
            const rule = r as Record<string, unknown>;
            const full = String(rule.text ?? "");
            const isOpen = expanded === i;
            return (
              <tr key={i} onClick={() => setExpanded(isOpen ? null : i)} style={{ cursor: "pointer" }}>
                <td className="tabular-nums">{String(rule.rule_id ?? "")}</td>
                <td>{String(rule.title ?? "")}</td>
                <td className="muted" style={{ maxWidth: "32rem" }}>
                  {isOpen || full.length <= 160 ? full : `${full.slice(0, 160)}…`}
                  {full.length > 160 && <span style={{ color: "var(--series-blue)", marginLeft: "0.4rem" }}>{isOpen ? "▲ less" : "▼ more"}</span>}
                </td>
              </tr>
            );
          })}
          {!data && !error && (
            <tr>
              <td colSpan={3} className="muted">
                No search yet.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </section>
  );
}

export default function DataTab() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", maxWidth: "56rem" }}>
      <RouterWidget />
      <CardLookup />
      <RuleLookup />
    </div>
  );
}
