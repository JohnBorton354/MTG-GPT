import GraphExplorer from "./GraphExplorer";
import type { FilterDimension } from "./filterTypes";

const FILTERS: FilterDimension[] = [
  {
    kind: "property",
    label: "Chapter",
    property: "chapter",
    valuesQuery: "MATCH (r:Rule) RETURN DISTINCT r.chapter ORDER BY r.chapter",
  },
  {
    kind: "relatedNode",
    label: "Keyword",
    relType: "DEFINED_BY",
    direction: "in",
    targetLabel: "Glossary",
    targetProperty: "title",
    valuesQuery: "MATCH (g:Glossary) RETURN DISTINCT g.title ORDER BY g.title",
  },
];

export default function RulesGraphTab() {
  return (
    <GraphExplorer
      graph="rules"
      title="Rules + glossary graph"
      primaryLabel="Rule"
      filters={FILTERS}
      description="Click a node to expand its neighbors and see its properties. No cards in this
        graph by design - see the Cards and Combined tabs for those."
    />
  );
}
