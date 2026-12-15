import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { ChatMessage, LoraRun, ModelDef, ModelStatus, TrainingVersion } from "./types";

interface AppState {
  models: ModelDef[];
  trainingVersions: Record<string, TrainingVersion[]>; // keyed by modelId, newest last
  loraRuns: Record<string, LoraRun[]>; // keyed by modelId, newest last - LoraAdapterModelDef only
  chatHistory: ChatMessage[];

  addModel: (model: ModelDef) => void;
  removeModel: (id: string) => void;
  setModelStatus: (id: string, status: ModelStatus) => void;

  addTrainingVersion: (version: TrainingVersion) => void;
  updateTrainingVersion: (modelId: string, versionId: string, patch: Partial<TrainingVersion>) => void;
  removeTrainingVersion: (modelId: string, versionId: string) => void;

  addLoraRun: (run: LoraRun) => void;
  updateLoraRun: (modelId: string, runId: string, patch: Partial<LoraRun>) => void;

  addChatMessage: (msg: ChatMessage) => void;
  clearChat: () => void;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      models: [],
      trainingVersions: {},
      loraRuns: {},
      chatHistory: [],

      addModel: (model) => set((s) => ({ models: [...s.models, model] })),
      removeModel: (id) =>
        set((s) => ({
          models: s.models.filter((m) => m.id !== id),
          trainingVersions: Object.fromEntries(
            Object.entries(s.trainingVersions).filter(([k]) => k !== id)
          ),
          loraRuns: Object.fromEntries(Object.entries(s.loraRuns).filter(([k]) => k !== id)),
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

      addLoraRun: (run) =>
        set((s) => ({
          loraRuns: { ...s.loraRuns, [run.modelId]: [...(s.loraRuns[run.modelId] ?? []), run] },
        })),
      updateLoraRun: (modelId, runId, patch) =>
        set((s) => ({
          loraRuns: {
            ...s.loraRuns,
            [modelId]: (s.loraRuns[modelId] ?? []).map((r) => (r.id === runId ? { ...r, ...patch } : r)),
          },
        })),

      addChatMessage: (msg) => set((s) => ({ chatHistory: [...s.chatHistory, msg] })),
      clearChat: () => set({ chatHistory: [] }),
    }),
    { name: "mtg-gpt-store-v2" }
  )
);
