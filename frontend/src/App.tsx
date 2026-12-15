import { useUiStore } from "./uiStore";
import DataTab from "./tabs/DataTab";
import BuilderTab from "./tabs/BuilderTab";
import ModelsTab from "./tabs/ModelsTab";
import TrainingTab from "./tabs/TrainingTab";
import ChatTab from "./tabs/ChatTab";
import CompareTab from "./tabs/CompareTab";
import HelpTab from "./tabs/HelpTab";
import CardGeneratorTab from "./tabs/CardGeneratorTab";
import GraphTab from "./tabs/GraphTab";

const TABS = [
  { id: "data", label: "Data", render: () => <DataTab /> },
  { id: "graph", label: "Graph", render: () => <GraphTab /> },
  { id: "builder", label: "Build Model", render: () => <BuilderTab /> },
  { id: "models", label: "Models", render: () => <ModelsTab /> },
  { id: "training", label: "Training", render: () => <TrainingTab /> },
  { id: "chat", label: "Chat", render: () => <ChatTab /> },
  { id: "generate", label: "Generate", render: () => <CardGeneratorTab /> },
  { id: "compare", label: "Compare", render: () => <CompareTab /> },
  { id: "help", label: "Help", render: () => <HelpTab /> },
] as const;

export default function App() {
  const active = useUiStore((s) => s.activeTab);
  const setActive = useUiStore((s) => s.setActiveTab);
  const activeTab = TABS.find((t) => t.id === active) ?? TABS[0];

  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>MTG-GPT</h1>
        <span className="subtitle">Commander-only for now · self-trained models, no hosted LLM — model workbench</span>
      </header>
      <div className="app-body-row">
        <nav className="tab-nav">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              className={tab.id === active ? "active" : ""}
              onClick={() => setActive(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
        <main className="tab-body">{activeTab.render()}</main>
      </div>
    </div>
  );
}
