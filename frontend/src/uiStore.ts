import { create } from "zustand";

interface UiState {
  activeTab: string;
  trainingTargetModelId: string | null;
  setActiveTab: (tab: string) => void;
  goToTraining: (modelId: string) => void;
}

export const useUiStore = create<UiState>((set) => ({
  activeTab: "data",
  trainingTargetModelId: null,
  setActiveTab: (tab) => set({ activeTab: tab }),
  goToTraining: (modelId) => set({ activeTab: "training", trainingTargetModelId: modelId }),
}));
