"""In-process orchestration for background training runs, used by api.py's /api/train endpoints.

A training run (train.run_pretrain) blocks for the duration of the run, but an HTTP request
can't - so /api/train/start hands the run_id back immediately and the actual training happens
on a background thread while the frontend polls /api/train/{run_id} for progress. Runs are
tracked only in this process's memory (_stop_events below) plus whatever train.run_pretrain
itself writes to the registry on disk; restarting the API server loses the ability to stop a
run still in flight (its thread is gone), though the registry files for whatever it already
completed/wrote survive. That's an acceptable gap for a single local-dev process - a real
deployment would hand this off to an actual job queue instead of a thread dict.
"""
import json
import threading

from . import registry, train
from .models.gpt import GPTConfig

_lock = threading.Lock()
_stop_events: dict[str, threading.Event] = {}
_pause_events: dict[str, threading.Event] = {}


def start_run(
    *, layers, n_embd, block_size, source, sample_size, batch_size, val_split, epochs, purpose,
    device="auto", tier=None, lr=None, warmup_steps=None, weight_decay=None, grad_clip=None,
):
    """Validates the request, mints a run_id synchronously, then launches training on a daemon
    thread and returns immediately - the caller (api.py) never blocks on the training itself.

    layers/n_embd/block_size are the exact architecture payload GPTConfig accepts (see
    models/gpt.py's docstring for the per-kind spec shape) - every architecture the Build Model
    tab can construct goes through this one path, there is no tier-name allowlist anymore.
    Validation reuses GPTConfig.__post_init__ itself (vocab_size=1 is a throwaway placeholder -
    the real run rebuilds its own GPTConfig with the actual corpus vocab size once the corpus is
    pulled) rather than duplicating the same per-kind checks here. `tier`, if the caller happens
    to know one (e.g. the frontend knows it started from the "nano" preset), is passed straight
    through as a display label only - see train.run_pretrain's docstring.
    """
    try:
        GPTConfig(vocab_size=1, block_size=block_size, layers=layers, n_embd=n_embd)
    except ValueError as exc:
        raise ValueError(f"invalid architecture: {exc}") from exc
    if sample_size < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("sample_size, batch_size, and epochs must all be at least 1")

    # Mirrors simulate.ts's totalSteps formula (ceil(sampleSize/batchSize) * epochs) so a real
    # run and the simulated preview of the same config take a comparable number of steps; capped
    # well above the simulation's 200-step ceiling since a real run has no UI-smoothness reason
    # to stay that short, but still bounded so a typo'd huge sampleSize can't tie up the process.
    steps_per_epoch = -(-sample_size // batch_size)  # ceiling division without importing math
    max_steps = max(10, min(2000, steps_per_epoch * epochs))

    run_id = registry.new_run_id("gen-pretrain")
    stop_event, pause_event = threading.Event(), threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event
        _pause_events[run_id] = pause_event

    def _run():
        try:
            train.run_pretrain(
                layers=layers, n_embd=n_embd, block_size=block_size,
                source=source, max_steps=max_steps, device=device, purpose=purpose,
                sample_size=sample_size, val_split=val_split, run_id=run_id,
                should_stop=stop_event.is_set, should_pause=pause_event.is_set, tier=tier,
                lr=lr, warmup_steps=warmup_steps, weight_decay=weight_decay, grad_clip=grad_clip,
            )
        except Exception:
            pass  # already recorded as meta.status == "error" by run_pretrain itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)
                _pause_events.pop(run_id, None)

    threading.Thread(target=_run, daemon=True, name=f"train-{run_id}").start()
    return run_id


def stop_run(run_id):
    """Signals the run's cooperative-cancellation event; returns False if the run isn't
    currently tracked (already finished, errored, or never started in this process)."""
    with _lock:
        ev = _stop_events.get(run_id)
    if ev is None:
        return False
    ev.set()
    return True


def pause_run(run_id):
    """Signals the run's pause event; returns False if the run isn't currently tracked."""
    with _lock:
        ev = _pause_events.get(run_id)
    if ev is None:
        return False
    ev.set()
    return True


def resume_run(run_id):
    """Re-validates "paused" status here (train.resume_pretrain also does, but checking before
    launching the thread lets a bad resume request 400 immediately)."""
    run = registry.load_run(run_id)
    if run is None:
        raise ValueError(f"no run found: {run_id!r}")
    if run["meta"].get("status") != "paused":
        raise ValueError(f"run {run_id!r} has status {run['meta'].get('status')!r}, not 'paused'")

    stop_event, pause_event = threading.Event(), threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event
        _pause_events[run_id] = pause_event

    def _run():
        try:
            train.resume_pretrain(run_id, should_stop=stop_event.is_set, should_pause=pause_event.is_set)
        except Exception:
            pass  # already recorded as meta.status == "error" by resume_pretrain itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)
                _pause_events.pop(run_id, None)

    threading.Thread(target=_run, daemon=True, name=f"train-resume-{run_id}").start()
    return run_id


def get_status(run_id):
    run = registry.load_run(run_id)
    if run is None:
        return None
    tokens_per_step = _tokens_per_step(run)
    return {
        "meta": run["meta"],
        "points": _read_points(run_id, tokens_per_step),
        "samples": _read_samples(run_id),
        "layer_stats": _read_layer_stats(run_id),
    }


def _tokens_per_step(run):
    """batch_size * block_size * grad_accum_steps - constant for the whole run, used to turn
    cumulative elapsed_s into a tokens/sec throughput figure. None if either arch.json or
    train.json is missing (shouldn't happen for a run that's gotten far enough to log any
    points at all, but get_status is also called while a run is still very early)."""
    arch, train_cfg = run.get("arch"), run.get("train")
    if not arch or not train_cfg:
        return None
    return train_cfg["batch_size"] * arch["block_size"] * train_cfg.get("grad_accum_steps", 1)


def _read_points(run_id, tokens_per_step=None):
    """train.train() logs loss, val_loss, and sample records as separate sparse JSONL records
    at different cadences (log_every vs. eval_interval) - this reshapes the loss/lr/grad_norm
    records into the frontend's one-record-per-point shape. valLoss is forward-filled from the
    most recent eval, so it's None for every loss point logged before the first eval_interval;
    lr/gradNorm/tokensPerSec are only present on loss records to begin with, so no fill-forward
    is needed for them. tokensPerSec is a cumulative average (total tokens processed so far /
    total elapsed_s so far), not an instantaneous per-step rate."""
    path = registry.run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return []

    last_val_loss = None
    points = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if "val_loss" in rec:
            last_val_loss = rec["val_loss"]
            continue
        if "sample" in rec or "layer_stats" in rec:
            continue  # handled by _read_samples / _read_layer_stats, not a loss point
        point = {
            "step": rec["step"], "loss": rec["loss"], "valLoss": last_val_loss,
            "lr": rec.get("lr"), "gradNorm": rec.get("grad_norm"),
        }
        if tokens_per_step is not None and rec.get("elapsed_s"):
            point["tokensPerSec"] = (rec["step"] + 1) * tokens_per_step / rec["elapsed_s"]
        points.append(point)
    return points


def _read_samples(run_id):
    """Ordered [{step, text}] list of generate_sample()'s output, logged at eval_interval
    cadence alongside val_loss - see train.train()'s docstring."""
    path = registry.run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return []
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if "sample" in rec:
            samples.append({"step": rec["step"], "text": rec["sample"]})
    return samples


def _read_layer_stats(run_id):
    """Only the latest per-layer mean-abs-activation snapshot - a live diagram has no use for
    history, and this keeps the response small regardless of run length. None before the first
    eval_interval checkpoint, not an empty list - the frontend treats those differently (no data
    yet vs. an architecture with zero layers, which can't happen anyway)."""
    path = registry.run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return None
    latest = None
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if "layer_stats" in rec:
            latest = rec["layer_stats"]
    return latest
