import { getLoraStatus, pauseLora, resumeLora, startLora, stopLora, type LoraStartConfig } from "../api";
import type { TrainingPoint } from "../types";

const POLL_MS = 600;

export type RealLoraOutcome = "completed" | "paused" | "stopped" | "error";

export interface RealLoraHandle {
  runId: string;
  cancel: () => void; // stop (not resumable)
  pause: () => Promise<void>; // resumable - the backend transitions to "paused", picked up by the next poll
}

function pollLoop(
  runId: string,
  onPoints: (points: TrainingPoint[]) => void,
  onDone: (outcome: RealLoraOutcome, error?: string) => void
): { cancel: () => void } {
  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const poll = async () => {
    if (cancelled) return;
    try {
      const status = await getLoraStatus(runId);
      if (cancelled) return;
      onPoints(status.points.map((p) => ({ step: p.step, loss: p.loss, valLoss: p.valLoss, lr: p.lr, gradNorm: p.gradNorm })));
      if (status.status === "running") {
        timer = setTimeout(poll, POLL_MS);
      } else {
        onDone(status.status as RealLoraOutcome, status.error ?? undefined);
      }
    } catch (err) {
      if (!cancelled) onDone("error", err instanceof Error ? err.message : String(err));
    }
  };
  timer = setTimeout(poll, POLL_MS);

  return {
    cancel: () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    },
  };
}

/** Starts a new gen-lora run (POST /api/lora/start) and polls for progress. Mirrors
 * training/realTrain.ts's shape (startRealTraining) - see that module for why a plain
 * setTimeout poll loop, not push/streaming. */
export async function startRealLora(
  cfg: LoraStartConfig,
  onPoints: (points: TrainingPoint[]) => void,
  onDone: (outcome: RealLoraOutcome, error?: string) => void
): Promise<RealLoraHandle> {
  const { run_id } = await startLora(cfg);
  const loop = pollLoop(run_id, onPoints, onDone);
  return {
    runId: run_id,
    cancel: () => {
      loop.cancel();
      stopLora(run_id).catch(() => {}); // best-effort - a dead backend just leaves it unstoppable server-side
    },
    pause: async () => {
      await pauseLora(run_id);
    },
  };
}

/** Resumes a "paused" gen-lora run (POST /api/lora/{run_id}/resume) and polls the same way. */
export async function resumeRealLora(
  runId: string,
  onPoints: (points: TrainingPoint[]) => void,
  onDone: (outcome: RealLoraOutcome, error?: string) => void
): Promise<RealLoraHandle> {
  await resumeLora(runId);
  const loop = pollLoop(runId, onPoints, onDone);
  return {
    runId,
    cancel: () => {
      loop.cancel();
      stopLora(runId).catch(() => {});
    },
    pause: async () => {
      await pauseLora(runId);
    },
  };
}
