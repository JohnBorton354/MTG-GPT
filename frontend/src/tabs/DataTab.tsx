import { useState } from "react";
import QueryInspector from "./data/QueryInspector";
import CardBrowser from "./data/CardBrowser";
import RulesBrowser from "./data/RulesBrowser";
import TrainingPools from "./data/TrainingPools";

const SUB_TABS = [
  { id: "query", label: "Query", render: () => <QueryInspector /> },
  { id: "cards", label: "Cards", render: () => <CardBrowser /> },
  { id: "rules", label: "Rules", render: () => <RulesBrowser /> },
  { id: "pools", label: "Training Pools", render: () => <TrainingPools /> },
] as const;

export default function DataTab() {
  const [active, setActive] = useState<(typeof SUB_TABS)[number]["id"]>("query");
  const activeTab = SUB_TABS.find((t) => t.id === active) ?? SUB_TABS[0];

  return (
    <div style={{ maxWidth: "72rem" }}>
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
