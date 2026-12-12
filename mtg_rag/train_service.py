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
from .models.sizing import PRESETS

_lock = threading.Lock()
_stop_events: dict[str, threading.Event] = {}


def start_run(*, tier, source, sample_size, batch_size, val_split, epochs, purpose, device="auto"):
    """Validates the request, mints a run_id synchronously, then launches training on a daemon
    thread and returns immediately - the caller (api.py) never blocks on the training itself."""
    if tier not in PRESETS:
        raise ValueError(
            f"tier {tier!r} has no backend architecture yet - only {list(PRESETS)} train for "
            "real today; custom/hybrid architectures still need the simulated preview."
        )
    if sample_size < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("sample_size, batch_size, and epochs must all be at least 1")

    # Mirrors simulate.ts's totalSteps formula (ceil(sampleSize/batchSize) * epochs) so a real
    # run and the simulated preview of the same config take a comparable number of steps; capped
    # well above the simulation's 200-step ceiling since a real run has no UI-smoothness reason
    # to stay that short, but still bounded so a typo'd huge sampleSize can't tie up the process.
    steps_per_epoch = -(-sample_size // batch_size)  # ceiling division without importing math
    max_steps = max(10, min(2000, steps_per_epoch * epochs))

    run_id = registry.new_run_id("gen-pretrain")
    stop_event = threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event

    def _run():
        try:
            train.run_pretrain(
                tier=tier, source=source, max_steps=max_steps, device=device, purpose=purpose,
                sample_size=sample_size, val_split=val_split, run_id=run_id,
                should_stop=stop_event.is_set,
            )
        except Exception:
            pass  # already recorded as meta.status == "error" by run_pretrain itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)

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


def get_status(run_id):
    run = registry.load_run(run_id)
    if run is None:
        return None
    return {"meta": run["meta"], "points": _read_points(run_id)}


def _read_points(run_id):
    """train.train() logs loss and val_loss as separate sparse JSONL records at different
    cadences (log_every vs. eval_interval) - this reshapes them into the frontend's
    one-record-per-point {step, loss, valLoss} shape. valLoss is forward-filled from the most
    recent eval, so it's None for every loss point logged before the first eval_interval."""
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
        points.append({"step": rec["step"], "loss": rec["loss"], "valLoss": last_val_loss})
    return points
