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
    extraHop: { relType: "HAS_KEYWORD", targetLabel: "Card", direction: "in" },
  },
];

export default function CombinedGraphTab() {
  return (
    <GraphExplorer
      graph="combined"
      title="Combined rules + cards graph"
      primaryLabel="Rule"
      filters={FILTERS}
      description="The bridge between the other two graphs - pick a keyword to see the rule that
        defines it and every card that has it, in one subgraph."
    />
  );
}
