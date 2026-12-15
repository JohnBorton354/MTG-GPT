"""In-process orchestration for background SFT (card generation) runs, used by api.py's
/api/sft endpoints. Mirrors dpo_service.py's shape exactly (a thread dict + cooperative stop
events, the same "validate synchronously, mint a run_id, launch a daemon thread, return
immediately" pattern) - see that module's docstring for the tradeoffs of tracking runs
in-process rather than via a real job queue, which apply here unchanged.
"""
import json
import threading

from . import registry, train_sft

_lock = threading.Lock()
_stop_events: dict[str, threading.Event] = {}


def start_run(*, parent_run_id, sample_size, batch_size, val_split, max_steps, device="auto", lr=None, warmup_steps=None, grad_clip=None):
    """Validates the parent run synchronously (must exist, must be a completed pretraining run)
    so a bad parent_run_id fails the HTTP request immediately rather than surfacing only once a
    background thread has already started and failed - then mints a run_id, launches SFT
    training on a daemon thread, and returns right away."""
    parent = registry.load_run(parent_run_id)
    if parent is None:
        raise ValueError(f"no run found: {parent_run_id!r}")
    if parent["meta"].get("status") != "completed":
        raise ValueError(f"parent run {parent_run_id!r} has status {parent['meta'].get('status')!r}, not 'completed'")
    if parent["meta"].get("kind") != "gen-pretrain":
        raise ValueError(f"parent run {parent_run_id!r} is a {parent['meta'].get('kind')!r} run, not 'gen-pretrain'")
    if sample_size is not None and sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    if batch_size < 1 or max_steps < 1:
        raise ValueError("batch_size and max_steps must both be at least 1")

    run_id = registry.new_run_id("gen-sft")
    stop_event = threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event

    def _run():
        try:
            train_sft.run_sft(
                parent_run_id, sample_size=sample_size, batch_size=batch_size, val_split=val_split,
                max_steps=max_steps, device=device, run_id=run_id, should_stop=stop_event.is_set,
                lr=lr, warmup_steps=warmup_steps, grad_clip=grad_clip,
            )
        except Exception:
            pass  # already recorded as meta.status == "error" by run_sft itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)

    threading.Thread(target=_run, daemon=True, name=f"sft-{run_id}").start()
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
    """Reshapes train_sft.train_sft's sparse per-cadence JSONL records (loss+lr every log_every
    steps; val_loss every eval_interval steps) into the frontend's one-record-per-point shape -
    same forward-fill approach train_service.py's _read_points uses for valLoss."""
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
        points.append({"step": rec["step"], "loss": rec["loss"], "valLoss": last_val_loss, "lr": rec.get("lr")})
    return points
