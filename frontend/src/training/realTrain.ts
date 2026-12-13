import { getTrainingStatus, startTraining, stopTraining } from "../api";
import type { ArchConfig, LayerBlock, TrainingConfig, TrainingPoint, TrainingSample } from "../types";

const POLL_MS = 600;

export type RealTrainOutcome = "completed" | "stopped" | "error";

export interface RealTrainHandle {
  runId: string;
  cancel: () => void;
}

/** Everything one poll of /api/train/{run_id} can produce, bundled into one callback rather
 * than a growing list of positional callbacks as more visualizations (samples, layer stats)
 * get added alongside the original loss points. */
export interface RealTrainUpdate {
  points: TrainingPoint[];
  samples: TrainingSample[];
  layerStats: number[] | null;
}

/** Converts one frontend LayerBlock (camelCase, carries a frontend-only `id`) into the plain
 * snake_case dict shape mtg_rag/models/gpt.py's GPTConfig expects - see that file's docstring
 * for the authoritative per-kind spec shape. Every architecture the Build Model tab can
 * construct goes through this one conversion; there is no separate "preset" path anymore. */
function toBackendLayerSpec(layer: LayerBlock): Record<string, unknown> {
  switch (layer.kind) {
    case "attention":
    case "local_attention":
      return {
        kind: layer.kind,
        n_head: layer.nHead,
        ...(layer.nKvHead != null && layer.nKvHead !== layer.nHead ? { n_kv_head: layer.nKvHead } : {}),
        ...(layer.kind === "local_attention" ? { window_size: layer.windowSize } : {}),
      };
    case "mlp":
      return { kind: "mlp", hidden_mult: layer.hiddenMult };
    case "gated_mlp":
      return { kind: "gated_mlp", hidden_mult: layer.hiddenMult };
    case "conv1d":
      return { kind: "conv1d", kernel_size: layer.kernelSize, depthwise: layer.depthwise ?? false };
    case "norm":
      return { kind: "norm", variant: layer.variant ?? "layer" };
  }
}

/**
 * Starts a real backend training run (mtg_rag/train.py's PyTorch pretraining loop, via
 * /api/train/start) and polls /api/train/{run_id} for progress - there's no push/streaming
 * transport in this app, so a plain setTimeout poll loop is the same shape as every other
 * network call here (api.ts's request()), just repeated.
 *
 * Mirrors training/simulate.ts's signature (cfg, onPoints, onDone) as closely as the extra
 * run_id plumbing allows, so TrainingTab.tsx can swap between the two with minimal branching -
 * onUpdate stands in for simulate.ts's onPoints, carrying samples/layerStats alongside points.
 * Throws if the initial /api/train/start call fails (e.g. a malformed architecture the frontend
 * somehow let through, or the backend being unreachable) - the caller is expected to catch that
 * and fall back to the simulation, since this function hasn't started polling yet at that point.
 */
export async function startRealTraining(
  cfg: TrainingConfig,
  arch: ArchConfig,
  purpose: string | undefined,
  onUpdate: (update: RealTrainUpdate) => void,
  onDone: (outcome: RealTrainOutcome, error?: string) => void
): Promise<RealTrainHandle> {
  const { run_id } = await startTraining({
    layers: arch.layers.map(toBackendLayerSpec),
    n_embd: arch.nEmbd,
    block_size: arch.blockSize,
    source: cfg.sourceIndex,
    sample_size: cfg.sampleSize,
    batch_size: cfg.batchSize,
    val_split: cfg.valSplit,
    epochs: cfg.epochs,
    purpose,
    tier: arch.tier === "custom" ? null : arch.tier,
    lr: cfg.learningRate,
    warmup_steps: cfg.warmupSteps,
    weight_decay: cfg.weightDecay,
    grad_clip: cfg.gradClip,
  });

  let cancelled = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const poll = async () => {
    if (cancelled) return;
    try {
      const status = await getTrainingStatus(run_id);
      if (cancelled) return;
      onUpdate({
        points: status.points.map((p) => ({
          step: p.step, loss: p.loss, valLoss: p.valLoss,
          lr: p.lr, gradNorm: p.gradNorm, tokensPerSec: p.tokensPerSec,
        })),
        samples: status.samples,
        layerStats: status.layer_stats ?? null,
      });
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
