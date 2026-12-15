// Shared by all three Graph tabs - see GraphExplorer.tsx for how these get rendered and turned
// into Cypher. Two filter kinds because the graphs need both: a plain property-equality filter
// on the primary node itself (Rule.chapter), and a filter that walks an edge out to a separate
// attribute node (Card -[:HAS_TYPE]-> Type).

export interface PropertyFilterDimension {
  kind: "property";
  label: string;
  property: string; // property name on the primary node
  valuesQuery: string; // Cypher returning one column of distinct string values
}

export interface RelatedNodeFilterDimension {
  kind: "relatedNode";
  label: string;
  relType: string;
  direction: "out" | "in"; // "out": (primary)-[:rel]->(target); "in": (primary)<-[:rel]-(target)
  targetLabel: string;
  targetProperty?: string; // defaults to "name" - Rule/Glossary nodes use "title" instead
  valuesQuery: string;
  // One more hop past the matched target node, e.g. Combined's Keyword dimension continuing
  // Glossary -[:DEFINED_BY]-> Rule so picking a keyword also surfaces the rule that defines it.
  extraHop?: { relType: string; targetLabel: string; direction: "out" | "in" };
}

export type FilterDimension = PropertyFilterDimension | RelatedNodeFilterDimension;

function escapeCypherString(s: string): string {
  return s.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

export function buildFilterCypher(
  primaryLabel: string,
  selections: { dim: FilterDimension; value: string }[],
): string {
  const matches: string[] = [`MATCH (n0:${primaryLabel})`];
  const wheres: string[] = [];
  const returns: string[] = ["n0"];
  let hop = 0;

  for (const { dim, value } of selections) {
    const v = escapeCypherString(value);
    if (dim.kind === "property") {
      wheres.push(`n0.${dim.property} = "${v}"`);
      continue;
    }
    hop += 1;
    const e = `e${hop}`;
    const t = `t${hop}`;
    const prop = dim.targetProperty ?? "name";
    matches.push(
      dim.direction === "out"
        ? `MATCH (n0)-[${e}:${dim.relType}]->(${t}:${dim.targetLabel} {${prop}: "${v}"})`
        : `MATCH (n0)<-[${e}:${dim.relType}]-(${t}:${dim.targetLabel} {${prop}: "${v}"})`,
    );
    returns.push(e, t);
    if (dim.extraHop) {
      hop += 1;
      const e2 = `e${hop}`;
      const t2 = `t${hop}`;
      matches.push(
        dim.extraHop.direction === "out"
          ? `MATCH (${t})-[${e2}:${dim.extraHop.relType}]->(${t2}:${dim.extraHop.targetLabel})`
          : `MATCH (${t})<-[${e2}:${dim.extraHop.relType}]-(${t2}:${dim.extraHop.targetLabel})`,
      );
      returns.push(e2, t2);
    }
  }

  const lines = [...matches];
  if (wheres.length) lines.push(`WHERE ${wheres.join(" AND ")}`);
  lines.push(`RETURN ${returns.join(", ")}`);
  lines.push("LIMIT 300");
  return lines.join("\n");
}
