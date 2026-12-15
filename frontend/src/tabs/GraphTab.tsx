import { useState } from "react";
import RulesGraphTab from "./graph/RulesGraphTab";
import CardsGraphTab from "./graph/CardsGraphTab";
import CombinedGraphTab from "./graph/CombinedGraphTab";

const SUB_TABS = [
  { id: "rules", label: "Rules", render: () => <RulesGraphTab /> },
  { id: "cards", label: "Cards", render: () => <CardsGraphTab /> },
  { id: "combined", label: "Combined", render: () => <CombinedGraphTab /> },
] as const;

export default function GraphTab() {
  const [active, setActive] = useState<(typeof SUB_TABS)[number]["id"]>("rules");
  const activeTab = SUB_TABS.find((t) => t.id === active) ?? SUB_TABS[0];

  return (
    <div>
      <div style={{ display: "flex", gap: "0.4rem", marginBottom: "1rem", borderBottom: "1px solid var(--border)", paddingBottom: "0.6rem" }}>
        {SUB_TABS.map((t) => (
          <button
            key={t.id}
            className={t.id === active ? "primary" : "secondary"}
            onClick={() => setActive(t.id)}
            style={{ fontSize: "0.85rem" }}
          >
            {t.label}
          </button>
        ))}
      </div>
      {activeTab.render()}
    </div>
  );
}
