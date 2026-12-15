import GraphExplorer from "./GraphExplorer";
import type { FilterDimension } from "./filterTypes";

function attr(label: string, relType: string, targetLabel: string): FilterDimension {
  return {
    kind: "relatedNode",
    label,
    relType,
    direction: "out",
    targetLabel,
    valuesQuery: `MATCH (n:${targetLabel}) RETURN DISTINCT n.name ORDER BY n.name`,
  };
}

const FILTERS: FilterDimension[] = [
  attr("Supertype", "HAS_SUPERTYPE", "Supertype"),
  attr("Type", "HAS_TYPE", "Type"),
  attr("Subtype", "HAS_SUBTYPE", "Subtype"),
  attr("Color", "HAS_COLOR", "Color"),
  attr("Rarity", "HAS_RARITY", "Rarity"),
  attr("Set", "IN_SET", "Set"),
  attr("Legal in format", "LEGAL_IN", "Format"),
  attr("Keyword", "HAS_KEYWORD", "Keyword"),
  attr("Theme", "HAS_THEME", "Theme"),
];

export default function CardsGraphTab() {
  return (
    <GraphExplorer
      graph="cards"
      title="Card attributes graph"
      primaryLabel="Card"
      filters={FILTERS}
      description="Every node except Card is an attribute (type, color, rarity, set, ...) - click
        one to pull in every card that shares it. No rules content in this graph by design - see
        the Combined tab for cards linked to rules."
    />
  );
}
