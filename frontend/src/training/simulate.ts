import type { TrainingConfig, TrainingPoint } from "../types";

/**
 * Stands in for a real PyTorch training loop (PLAN.md Phase 2). Shaped so the live-viz
 * toggle demonstrates the real tradeoff: per-step rendering vs. raw throughput.
 */
export function runTrainingSimulation(
  cfg: TrainingConfig,
  onPoints: (points: TrainingPoint[]) => void,
  onDone: () => void
): () => void {
  const totalSteps = Math.max(10, Math.min(200, Math.ceil(cfg.sampleSize / cfg.batchSize) * cfg.epochs));
  const points: TrainingPoint[] = [];
  let step = 0;
  let cancelled = false;

  const nextPoint = (s: number): TrainingPoint => {
    const progress = s / totalSteps;
    const loss = 2.5 * Math.exp(-3 * progress) + 0.05 + Math.random() * 0.08;
    const valLoss = 2.6 * Math.exp(-2.6 * progress) + 0.08 + Math.random() * 0.1;
    return { step: s, loss: Math.round(loss * 1000) / 1000, valLoss: Math.round(valLoss * 1000) / 1000 };
  };

  if (cfg.liveVisualization) {
    const interval = setInterval(() => {
      if (cancelled) return;
      step += 1;
      points.push(nextPoint(step));
      onPoints([...points]);
      if (step >= totalSteps) {
        clearInterval(interval);
        onDone();
      }
    }, 120);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }

  const tick = () => {
    if (cancelled) return;
    const chunkEnd = Math.min(totalSteps, step + 25);
    while (step < chunkEnd) {
      step += 1;
      points.push(nextPoint(step));
    }
    onPoints([...points]);
    if (step >= totalSteps) {
      onDone();
      return;
    }
    setTimeout(tick, 0);
  };
  setTimeout(tick, 0);
  return () => {
    cancelled = true;
  };
}
