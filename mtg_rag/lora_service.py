"""In-process orchestration for background LoRA runs, used by api.py's /api/lora endpoints.
Mirrors sft_service.py's shape (a thread dict + cooperative stop events) plus a second,
parallel _pause_events dict for pause/resume - the same pattern train_service.py's own
pause_run/resume_run addition uses for the scratch trainer. See that module's docstring for the
tradeoffs of tracking runs in-process rather than via a real job queue, which apply here
unchanged.
"""
import json
import threading

from . import lora_train, registry
from .lora_base import BASE_MODEL_IDS
from .lora_train import LORA_PURPOSES

_lock = threading.Lock()
_stop_events: dict[str, threading.Event] = {}
_pause_events: dict[str, threading.Event] = {}


def _launch(run_id, target, thread_name):
    def _run():
        try:
            target()
        except Exception:
            pass  # already recorded as meta.status == "error" by lora_train itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)
                _pause_events.pop(run_id, None)

    threading.Thread(target=_run, daemon=True, name=thread_name).start()


def start_run(
    *, purpose, base_model_id, mode="pretrain", source="both", sample_size=None, val_split=0.1,
    max_steps=200, device="auto", lr=None, warmup_steps=None, grad_clip=None,
    r=16, alpha=32, dropout=0.05, jsonl_path=None, checkpoint_every=None, keep_last_checkpoints=None,
):
    """Validates synchronously so a bad request 400s immediately rather than only after a
    background thread has already started and failed - then mints a run_id, launches LoRA
    training on a daemon thread, and returns right away."""
    if purpose not in LORA_PURPOSES:
        raise ValueError(f"purpose must be one of {LORA_PURPOSES}, got {purpose!r}")
    if base_model_id not in BASE_MODEL_IDS:
        raise ValueError(f"base_model_id must be one of {sorted(BASE_MODEL_IDS)}, got {base_model_id!r}")
    if mode not in ("pretrain", "sft"):
        raise ValueError(f"mode must be 'pretrain' or 'sft', got {mode!r}")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if mode == "sft" and not jsonl_path:
        raise ValueError("mode='sft' needs jsonl_path - run the relevant datagen/*.py script first")

    run_id = registry.new_run_id("gen-lora")
    stop_event, pause_event = threading.Event(), threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event
        _pause_events[run_id] = pause_event

    _launch(
        run_id,
        lambda: lora_train.run_lora_train(
            purpose, base_model_id, mode=mode, source=source, sample_size=sample_size, val_split=val_split,
            max_steps=max_steps, run_id=run_id, should_stop=stop_event.is_set, should_pause=pause_event.is_set,
            device=device, lr=lr, warmup_steps=warmup_steps, grad_clip=grad_clip, r=r, alpha=alpha, dropout=dropout,
            jsonl_path=jsonl_path, checkpoint_every=checkpoint_every, keep_last_checkpoints=keep_last_checkpoints,
        ),
        f"lora-{run_id}",
    )
    return run_id


def stop_run(run_id):
    with _lock:
        ev = _stop_events.get(run_id)
    if ev is None:
        return False
    ev.set()
    return True


def pause_run(run_id):
    """Signals the run's pause event; returns False if the run isn't currently tracked (already
    finished/errored, already paused, or never started in this process)."""
    with _lock:
        ev = _pause_events.get(run_id)
    if ev is None:
        return False
    ev.set()
    return True


def resume_run(run_id, max_steps=None, device=None, checkpoint_every=None, keep_last_checkpoints=None):
    """Re-validates "paused" status here (resume_lora_train also does, but checking before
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

    _launch(
        run_id,
        lambda: lora_train.resume_lora_train(
            run_id, max_steps=max_steps, device=device, should_stop=stop_event.is_set,
            should_pause=pause_event.is_set, checkpoint_every=checkpoint_every, keep_last_checkpoints=keep_last_checkpoints,
        ),
        f"lora-resume-{run_id}",
    )
    return run_id


def get_status(run_id):
    run = registry.load_run(run_id)
    if run is None:
        return None
    return {"meta": run["meta"], "points": _read_points(run_id)}


def _read_points(run_id):
    """Mirrors sft_service.py's _read_points, plus gradNorm (lora_train.train_lora logs it,
    train_sft.train_sft doesn't)."""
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
        points.append({
            "step": rec["step"], "loss": rec["loss"], "valLoss": last_val_loss,
            "lr": rec.get("lr"), "gradNorm": rec.get("grad_norm"),
        })
    return points
