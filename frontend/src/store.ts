import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { ChatMessage, ModelDef, TrainingVersion } from "./types";

interface AppState {
  models: ModelDef[];
  trainingVersions: Record<string, TrainingVersion[]>; // keyed by modelId, newest last
  chatHistory: ChatMessage[];

  addModel: (model: ModelDef) => void;
  removeModel: (id: string) => void;
  setModelStatus: (id: string, status: ModelDef["status"]) => void;

  addTrainingVersion: (version: TrainingVersion) => void;
  updateTrainingVersion: (modelId: string, versionId: string, patch: Partial<TrainingVersion>) => void;
  removeTrainingVersion: (modelId: string, versionId: string) => void;

  addChatMessage: (msg: ChatMessage) => void;
  clearChat: () => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      models: [],
      trainingVersions: {},
      chatHistory: [],

      addModel: (model) => set((s) => ({ models: [...s.models, model] })),
      removeModel: (id) =>
        set((s) => ({
          models: s.models.filter((m) => m.id !== id),
          trainingVersions: Object.fromEntries(
            Object.entries(s.trainingVersions).filter(([k]) => k !== id)
          ),
        })),
      setModelStatus: (id, status) =>
        set((s) => ({
          models: s.models.map((m) => (m.id === id ? { ...m, status } : m)),
        })),

      addTrainingVersion: (version) =>
        set((s) => ({
          trainingVersions: {
            ...s.trainingVersions,
            [version.modelId]: [...(s.trainingVersions[version.modelId] ?? []), version],
          },
        })),
      updateTrainingVersion: (modelId, versionId, patch) =>
        set((s) => ({
          trainingVersions: {
            ...s.trainingVersions,
            [modelId]: (s.trainingVersions[modelId] ?? []).map((v) =>
              v.id === versionId ? { ...v, ...patch } : v
            ),
          },
        })),
      removeTrainingVersion: (modelId, versionId) =>
        set((s) => ({
          trainingVersions: {
            ...s.trainingVersions,
            [modelId]: (s.trainingVersions[modelId] ?? []).filter((v) => v.id !== versionId),
          },
        })),

      addChatMessage: (msg) => set((s) => ({ chatHistory: [...s.chatHistory, msg] })),
      clearChat: () => set({ chatHistory: [] }),
    }),
    { name: "mtg-gpt-store-v2" }
  )
);
