import { getTrainingStatus, startTraining, stopTraining } from "../api";
import type { TrainingConfig, TrainingPoint } from "../types";

const POLL_MS = 600;

export type RealTrainOutcome = "completed" | "stopped" | "error";

export interface RealTrainHandle {
  runId: string;
  cancel: () => void;
}

/**
 * Starts a real backend training run (mtg_rag/train.py's PyTorch pretraining loop, via
 * /api/train/start) and polls /api/train/{run_id} for progress - there's no push/streaming
 * transport in this app, so a plain setTimeout poll loop is the same shape as every other
 * network call here (api.ts's request()), just repeated.
 *
 * Mirrors training/simulate.ts's signature (cfg, onPoints, onDone) as closely as the extra
 * run_id plumbing allows, so TrainingTab.tsx can swap between the two with minimal branching.
 * Throws if the initial /api/train/start call fails (e.g. unsupported tier, ES unreachable at
 * request time, backend not running) - the caller is expected to catch that and fall back to
 * the simulation, since this function hasn't started polling yet at that point.
 */
export async function startRealTraining(
  cfg: TrainingConfig,
  tier: string,
  purpose: string | undefined,
  onPoints: (points: TrainingPoint[]) => void,
  onDone: (outcome: RealTrainOutcome, error?: string) => void
): Promise<RealTrainHandle> {
  const { run_id } = await startTraining({
    tier,
    source: cfg.sourceIndex,
    sample_size: cfg.sampleSize,
    batch_size: cfg.batchSize,
    val_split: cfg.valSplit,
    epochs: cfg.epochs,
    purpose,
  });

  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const poll = async () => {
    if (cancelled) return;
    try {
      const status = await getTrainingStatus(run_id);
      if (cancelled) return;
      onPoints(status.points.map((p) => ({ step: p.step, loss: p.loss, valLoss: p.valLoss })));
      if (status.status === "running") {
        timer = setTimeout(poll, POLL_MS);
      } else {
        onDone(status.status as RealTrainOutcome, status.error ?? undefined);
      }
    } catch (err) {
      if (!cancelled) onDone("error", err instanceof Error ? err.message : String(err));
    }
  };
  timer = setTimeout(poll, POLL_MS);

  return {
    runId: run_id,
    cancel: () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      stopTraining(run_id).catch(() => {}); // best-effort - a dead backend just leaves it unstoppable server-side
    },
  };
}
