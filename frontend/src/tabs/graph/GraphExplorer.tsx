import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from "react-force-graph-2d";
import { ApiError, type GraphDegree, type GraphName, getGraphCenter, getGraphDegree, getGraphOverview, runCypher } from "../../api";
import type { CypherResult, GraphNode } from "../../types";
import { buildFilterCypher, type FilterDimension } from "./filterTypes";

// react-force-graph-2d/force-graph has no built-in double-click event - detected here by
// timing two same-node single clicks, the standard DOM-less way to layer dblclick semantics on
// top of a library that only exposes onNodeClick.
const DOUBLE_CLICK_MS = 400;
const HOP_OPTIONS = [1, 2, 3, 4] as const;

interface VizNode {
  id: number;
  labels: string[];
  properties: Record<string, unknown>;
  label: string;
  x?: number;
  y?: number;
}

interface VizLink {
  id: number;
  type: string;
  source: number;
  target: number;
}

const LABEL_PROPERTY_PRIORITY = ["rule_id", "title", "name"];

function displayLabel(n: GraphNode): string {
  const p = n.properties;
  if (n.labels.includes("Rule")) return [p.rule_id, p.title].filter(Boolean).join(" ") || `Rule ${n.id}`;
  for (const key of LABEL_PROPERTY_PRIORITY) {
    if (p[key]) return String(p[key]);
  }
  return n.labels[0] ?? String(n.id);
}

function readSeriesColor(varName: string, fallback: string): string {
  const v = getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  return v || fallback;
}

const LABEL_COLOR_VARS: Record<string, [string, string]> = {
  Rule: ["--series-blue", "#2a78d6"],
  Glossary: ["--series-yellow", "#eda100"],
  Card: ["--series-aqua", "#1baf7a"],
  Supertype: ["--series-violet", "#4a3aa7"],
  Type: ["--series-green", "#008300"],
  Subtype: ["--series-magenta", "#e87ba4"],
  Color: ["--series-orange", "#eb6834"],
  Rarity: ["--series-red", "#e34948"],
  Set: ["--series-aqua", "#1baf7a"],
  Format: ["--series-yellow", "#eda100"],
  Keyword: ["--series-blue", "#2a78d6"],
  Theme: ["--series-violet", "#4a3aa7"],
};

/** Node ids reachable from `startIds` within `maxHops` hops, walking `links` as undirected. */
function withinHops(startIds: Set<number>, links: VizLink[], maxHops: number): Set<number> {
  const adjacency = new Map<number, number[]>();
  for (const l of links) {
    (adjacency.get(l.source) ?? adjacency.set(l.source, []).get(l.source)!).push(l.target);
    (adjacency.get(l.target) ?? adjacency.set(l.target, []).get(l.target)!).push(l.source);
  }
  const visited = new Set(startIds);
  let frontier = [...startIds];
  for (let hop = 0; hop < maxHops; hop++) {
    const next: number[] = [];
    for (const id of frontier) {
      for (const neighbor of adjacency.get(id) ?? []) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          next.push(neighbor);
        }
      }
    }
    frontier = next;
  }
  return visited;
}

export interface GraphExplorerProps {
  graph: GraphName;
  title: string;
  description: string;
  primaryLabel: string; // the node label filters match against (Rule for rules/combined, Card for cards)
  filters: FilterDimension[];
}

export default function GraphExplorer({ graph, title, description, primaryLabel, filters }: GraphExplorerProps) {
  const nodesRef = useRef<Map<number, VizNode>>(new Map());
  const linksRef = useRef<Map<number, VizLink>>(new Map());
  const lastClickRef = useRef<{ id: number; time: number } | null>(null);
  const fgRef = useRef<ForceGraphMethods<VizNode, VizLink> | undefined>(undefined);
  // Recentering can leave the node set unchanged (e.g. the rules graph's overview already
  // shows everything) - without an explicit camera move, "center on this node" would otherwise
  // have no visible effect at all. Set right before a recenter's data change, consumed by
  // onEngineStop below once the force simulation has settled enough to fit a stable layout.
  const pendingFitRef = useRef(false);
  const [tick, setTick] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [centerId, setCenterId] = useState<number | null>(null);
  const [hopCount, setHopCount] = useState<(typeof HOP_OPTIONS)[number]>(2);
  const [selectedNode, setSelectedNode] = useState<VizNode | null>(null);
  const [selectedDegree, setSelectedDegree] = useState<GraphDegree | null>(null);
  const [truncatedNotice, setTruncatedNotice] = useState<string | null>(null);
  const [filterMatchIds, setFilterMatchIds] = useState<Set<number> | null>(null);

  const colors = useMemo(() => {
    const entries = Object.entries(LABEL_COLOR_VARS).map(
      ([label, [varName, fallback]]) => [label, readSeriesColor(varName, fallback)] as const,
    );
    return Object.fromEntries(entries) as Record<string, string>;
  }, []);

  const mergeNodes = (incoming: GraphNode[]) => {
    for (const n of incoming) {
      if (!nodesRef.current.has(n.id)) {
        nodesRef.current.set(n.id, { id: n.id, labels: n.labels, properties: n.properties, label: displayLabel(n) });
      }
    }
  };
  const mergeEdges = (incoming: { id: number; type: string; source: number; target: number }[]) => {
    for (const e of incoming) {
      if (!linksRef.current.has(e.id)) linksRef.current.set(e.id, e);
    }
  };
  const resetAndLoadOverview = () => {
    nodesRef.current = new Map();
    linksRef.current = new Map();
    setCenterId(null);
    setSelectedNode(null);
    setSelectedDegree(null);
    setFilterMatchIds(null);
    setLoading(true);
    setError(null);
    getGraphOverview(graph)
      .then((snap) => {
        mergeNodes(snap.nodes);
        mergeEdges(snap.edges);
        setTick((t) => t + 1);
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)))
      .finally(() => setLoading(false));
  };

  useEffect(resetAndLoadOverview, [graph]);

  const fullGraphData = useMemo(
    () => ({ nodes: [...nodesRef.current.values()], links: [...linksRef.current.values()] }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [tick],
  );

  // When a filter is active, hide everything more than 2 hops from a direct match instead of
  // just piling the matches on top of whatever was already on screen.
  const graphData = useMemo(() => {
    if (!filterMatchIds) return fullGraphData;
    const keep = withinHops(filterMatchIds, fullGraphData.links, 2);
    return {
      nodes: fullGraphData.nodes.filter((n) => keep.has(n.id)),
      links: fullGraphData.links.filter((l) => keep.has(l.source) && keep.has(l.target)),
    };
  }, [fullGraphData, filterMatchIds]);

  // Single click: just select the node, show its details, and fetch its degree counts - no
  // graph-data change. Double click (detected by timing, see DOUBLE_CLICK_MS): recenter the
  // whole view on it, loading everything within hopCount hops via one /api/graph/center call.
  // The two actions are deliberately distinct - clicking around to inspect nodes never changes
  // what's on screen.
  const selectNode = (id: number) => {
    setSelectedNode(nodesRef.current.get(id) ?? null);
    setSelectedDegree(null);
    getGraphDegree(graph, id)
      .then(setSelectedDegree)
      .catch(() => setSelectedDegree(null)); // non-critical - the rest of the panel still works
  };

  const handleNodeClick = (node: NodeObject<VizNode>) => {
    const id = node.id as number;
    const now = Date.now();
    const last = lastClickRef.current;
    if (last && last.id === id && now - last.time < DOUBLE_CLICK_MS) {
      lastClickRef.current = null;
      centerOnNode(id, node.labels[0]);
    } else {
      lastClickRef.current = { id, time: now };
      selectNode(id);
    }
  };

  const centerOnNode = async (id: number, label?: string) => {
    try {
      const snap = await getGraphCenter(graph, id, hopCount, label);
      nodesRef.current = new Map();
      linksRef.current = new Map();
      mergeNodes(snap.nodes);
      mergeEdges(snap.edges);
      setCenterId(id);
      selectNode(id);
      setFilterMatchIds(null);
      setTruncatedNotice(
        snap.truncated ? `Showing up to 500 nodes/edges within ${hopCount} hop${hopCount > 1 ? "s" : ""} - there are more than that.` : null,
      );
      pendingFitRef.current = true;
      setTick((t) => t + 1);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  // ---------- filter builder ----------
  const [dimensionValues, setDimensionValues] = useState<Record<string, string[]>>({});
  const [selections, setSelections] = useState<Record<string, string>>({});

  useEffect(() => {
    setDimensionValues({});
    setSelections({});
    let cancelled = false;
    Promise.all(
      filters.map((dim) =>
        runCypher(graph, dim.valuesQuery)
          .then((res) => [dim.label, res.rows.map((r) => String(r[0])).filter(Boolean)] as const)
          .catch(() => [dim.label, []] as const),
      ),
    ).then((pairs) => {
      if (!cancelled) setDimensionValues(Object.fromEntries(pairs));
    });
    return () => {
      cancelled = true;
    };
  }, [graph, filters]);

  const applyFilters = () => {
    const chosen = filters
      .filter((dim) => selections[dim.label])
      .map((dim) => ({ dim, value: selections[dim.label] }));
    if (chosen.length === 0) return;
    const cypher = buildFilterCypher(primaryLabel, chosen);
    setQuery(cypher);
    setConsoleOpen(true);
    runQuery(cypher);
  };

  const clearFilters = () => {
    setSelections({});
    setFilterMatchIds(null);
  };

  // ---------- Cypher console ----------
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [query, setQuery] = useState(`MATCH (n:${primaryLabel}) RETURN count(n)`);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<CypherResult | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);

  const runQuery = async (q: string) => {
    setRunning(true);
    setQueryError(null);
    try {
      const res = await runCypher(graph, q);
      setResult(res);
      const n0Index = res.columns.indexOf("n0");
      const matchedIds = new Set<number>();
      for (const row of res.rows) {
        row.forEach((cell, i) => {
          if (cell && typeof cell === "object" && "labels" in cell && "properties" in cell) {
            mergeNodes([cell as unknown as GraphNode]);
            if (i === n0Index) matchedIds.add((cell as unknown as GraphNode).id);
          } else if (cell && typeof cell === "object" && "type" in cell && "source" in cell && "target" in cell) {
            mergeEdges([cell as unknown as { id: number; type: string; source: number; target: number }]);
          }
        });
      }
      // Only a query that names its primary match column "n0" (the filter builder's convention,
      // and the console's default count query doesn't) drives the 2-hop hide - an arbitrary
      // console query with no n0 column leaves whatever's currently shown alone.
      if (n0Index >= 0 && matchedIds.size > 0) setFilterMatchIds(matchedIds);
      setTick((t) => t + 1);
    } catch (e) {
      setResult(null);
      setQueryError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  if (error && nodesRef.current.size === 0) {
    return (
      <div className="card" style={{ maxWidth: "36rem" }}>
        <p className="panel-title">Graph unavailable</p>
        <p className="secondary-text">{error}</p>
        <p className="muted" style={{ fontSize: "0.82rem" }}>
          Start FalkorDB with <code>docker compose up -d</code>, then build the graph with{" "}
          <code>python -m mtg_rag export-graph --recreate --graph {graph}</code>.
        </p>
      </div>
    );
  }

  const labelsPresent = [...new Set(graphData.nodes.flatMap((n) => n.labels))];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      {filters.length > 0 && (
        <div className="card">
          <p className="panel-title" style={{ margin: "0 0 0.6rem" }}>Filters</p>
          <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "flex-end" }}>
            {filters.map((dim) => (
              <label key={dim.label} className="secondary-text" style={{ fontSize: "0.78rem" }}>
                {dim.label}
                <select
                  value={selections[dim.label] ?? ""}
                  onChange={(e) => setSelections({ ...selections, [dim.label]: e.target.value })}
                  style={{ display: "block", minWidth: "9rem" }}
                >
                  <option value="">(any)</option>
                  {(dimensionValues[dim.label] ?? []).map((v) => (
                    <option key={v} value={v}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
            ))}
            <button className="primary" onClick={applyFilters} disabled={Object.values(selections).every((v) => !v)}>
              Apply filters
            </button>
            {filterMatchIds && (
              <button className="secondary" onClick={clearFilters}>
                Clear filters
              </button>
            )}
          </div>
          <p className="muted" style={{ fontSize: "0.76rem", marginTop: "0.5rem", marginBottom: 0 }}>
            Builds a Cypher query from your selections into the console below, runs it, and hides
            everything more than 2 hops from a match until you clear the filter.
          </p>
        </div>
      )}

      <div className="card" style={{ padding: 0, overflow: "hidden" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "0.75rem 1rem 0" }}>
          <p className="panel-title" style={{ margin: 0 }}>
            {title}
            {loading ? " — loading…" : ""}
          </p>
          <div style={{ display: "flex", gap: "1rem", fontSize: "0.78rem", flexWrap: "wrap", alignItems: "center", justifyContent: "flex-end" }}>
            <label className="secondary-text" style={{ display: "flex", alignItems: "center", gap: "0.3rem" }}>
              Hops on double-click
              <select value={hopCount} onChange={(e) => setHopCount(Number(e.target.value) as (typeof HOP_OPTIONS)[number])}>
                {HOP_OPTIONS.map((h) => (
                  <option key={h} value={h}>
                    {h}
                  </option>
                ))}
              </select>
            </label>
            {labelsPresent.map((l) => (
              <span key={l} className="secondary-text" style={{ display: "flex", alignItems: "center", gap: "0.3rem" }}>
                <span className="badge-dot" style={{ background: colors[l] ?? "#888" }} />
                {l}
              </span>
            ))}
          </div>
        </div>
        <p className="muted" style={{ fontSize: "0.78rem", margin: "0.4rem 1rem 0.75rem" }}>{description}</p>
        {truncatedNotice && (
          <p className="muted" style={{ fontSize: "0.76rem", margin: "0 1rem 0.5rem", color: "var(--series-orange)" }}>
            {truncatedNotice}
          </p>
        )}
        <div style={{ position: "relative", height: "680px" }}>
          <ForceGraph2D<VizNode, VizLink>
            ref={fgRef}
            graphData={graphData}
            height={680}
            nodeLabel={(n) => `${n.label} (${n.labels.join(", ")})`}
            nodeColor={(n) => (n.id === selectedNode?.id ? "#ffffff" : colors[n.labels[0] ?? ""] ?? "#888")}
            nodeCanvasObjectMode={(n) => (n.id === selectedNode?.id ? "before" : undefined)}
            nodeCanvasObject={(n, ctx) => {
              // Selected-node highlight ring, drawn under the node itself (nodeCanvasObjectMode
              // "before") - nodeColor alone (turned white above) already distinguishes it from
              // every other node's category color, this ring makes it unmissable at any zoom.
              if (n.id !== selectedNode?.id || n.x == null || n.y == null) return;
              ctx.beginPath();
              ctx.arc(n.x, n.y, 9, 0, 2 * Math.PI);
              ctx.strokeStyle = "#ffffff";
              ctx.lineWidth = 2;
              ctx.stroke();
            }}
            nodeRelSize={4}
            linkLabel={(l) => (l as unknown as VizLink).type}
            linkColor={() => "rgba(140,140,140,0.5)"}
            linkDirectionalArrowLength={3}
            linkDirectionalArrowRelPos={1}
            cooldownTicks={100}
            onNodeClick={handleNodeClick}
            onEngineStop={() => {
              if (pendingFitRef.current) {
                pendingFitRef.current = false;
                fgRef.current?.zoomToFit(400, 60);
              }
            }}
          />
          <div
            style={{
              position: "absolute", top: "0.75rem", right: "0.75rem", width: "22rem", maxHeight: "calc(100% - 1.5rem)",
              background: "var(--surface-1)", border: "1px solid var(--border)", borderRadius: "8px",
              boxShadow: "0 4px 16px rgba(0,0,0,0.25)", padding: "0.9rem", overflowY: "auto",
            }}
          >
            <p className="panel-title" style={{ margin: "0 0 0.6rem", fontSize: "0.85rem" }}>Node details</p>
            {selectedNode ? (
              <>
                <p style={{ fontWeight: 700, margin: "0 0 0.3rem", wordBreak: "break-word" }}>{selectedNode.label}</p>
                <p className="muted" style={{ fontSize: "0.72rem", marginTop: 0, marginBottom: "0.6rem" }}>
                  {selectedNode.labels.join(", ")} · node id {selectedNode.id}
                </p>
                <p className="secondary-text" style={{ fontSize: "0.76rem", marginTop: 0, marginBottom: "0.6rem" }}>
                  {selectedDegree
                    ? `${selectedDegree.direct.toLocaleString()} direct neighbor${selectedDegree.direct === 1 ? "" : "s"} · ${selectedDegree.within_2_hops.toLocaleString()} within 2 hops`
                    : "Loading neighbor counts…"}
                </p>
                <table style={{ fontSize: "0.78rem", marginBottom: "0.8rem" }}>
                  <tbody>
                    {Object.entries(selectedNode.properties).map(([k, v]) => (
                      <tr key={k}>
                        <td className="muted" style={{ verticalAlign: "top", paddingRight: "0.4rem" }}>{k}</td>
                        <td style={{ wordBreak: "break-word", whiteSpace: k === "text" ? "pre-wrap" : "normal" }}>
                          {Array.isArray(v) ? v.join(", ") || "—" : String(v)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="muted" style={{ fontSize: "0.76rem" }}>
                  {selectedNode.id === centerId
                    ? `The view is centered here - everything within ${hopCount} hop${hopCount > 1 ? "s" : ""} is loaded.`
                    : "Double-click this node to center the view on it and load its neighbors."}
                </p>
              </>
            ) : (
              <p className="muted" style={{ fontSize: "0.78rem" }}>Click a node to see its labels and properties. Double-click to center the view on it.</p>
            )}
            <hr style={{ border: "none", borderTop: "1px solid var(--border)", margin: "0.8rem 0" }} />
            <p className="muted" style={{ fontSize: "0.76rem", margin: 0 }}>
              {graphData.nodes.length.toLocaleString()} nodes, {graphData.links.length.toLocaleString()} edges shown
              {filterMatchIds ? " (filtered)" : ""}.
            </p>
          </div>
        </div>
      </div>

      <div className="card">
        <button className="secondary" onClick={() => setConsoleOpen((o) => !o)}>
          {consoleOpen ? "Hide" : "Show"} Cypher console
        </button>
        {consoleOpen && (
          <div style={{ marginTop: "0.75rem", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
            <textarea
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              rows={4}
              style={{ fontFamily: "monospace", fontSize: "0.85rem" }}
            />
            <div>
              <button className="primary" onClick={() => runQuery(query)} disabled={running || !query.trim()}>
                {running ? "Running…" : "Run"}
              </button>
            </div>
            {queryError && <div className="error-banner">{queryError}</div>}
            {result && (
              <div style={{ overflowX: "auto" }}>
                <table>
                  <thead>
                    <tr>
                      {result.columns.map((c) => (
                        <th key={c}>{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {result.rows.map((row, i) => (
                      <tr key={i}>
                        {row.map((v, j) => (
                          <td key={j}>{typeof v === "object" && v !== null ? JSON.stringify(v) : String(v)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
                {result.rows.length === 0 && <p className="muted">No rows.</p>}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
