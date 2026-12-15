"""In-process orchestration for background DPO alignment runs, used by api.py's /api/dpo
endpoints. Mirrors train_service.py's shape exactly (a thread dict + cooperative stop events,
the same "validate synchronously, mint a run_id, launch a daemon thread, return immediately"
pattern) - see that module's docstring for the tradeoffs of tracking runs in-process rather
than via a real job queue, which apply here unchanged.
"""
import json
import threading

from . import registry, train_dpo

_lock = threading.Lock()
_stop_events: dict[str, threading.Event] = {}


def start_run(
    *, parent_run_id, source, sample_size, batch_size, val_split, max_steps, beta,
    device="auto", lr=None, warmup_steps=None, grad_clip=None,
):
    """Validates the parent run synchronously (must exist, must be a completed pretraining
    run) so a bad parent_run_id fails the HTTP request immediately rather than surfacing only
    once a background thread has already started and failed - then mints a run_id, launches
    DPO training on a daemon thread, and returns right away."""
    parent = registry.load_run(parent_run_id)
    if parent is None:
        raise ValueError(f"no run found: {parent_run_id!r}")
    if parent["meta"].get("status") != "completed":
        raise ValueError(f"parent run {parent_run_id!r} has status {parent['meta'].get('status')!r}, not 'completed'")
    if parent["meta"].get("kind") != "gen-pretrain":
        raise ValueError(f"parent run {parent_run_id!r} is a {parent['meta'].get('kind')!r} run, not 'gen-pretrain'")
    if sample_size < 1 or batch_size < 1 or max_steps < 1:
        raise ValueError("sample_size, batch_size, and max_steps must all be at least 1")

    run_id = registry.new_run_id("gen-dpo")
    stop_event = threading.Event()
    with _lock:
        _stop_events[run_id] = stop_event

    def _run():
        try:
            train_dpo.run_dpo(
                parent_run_id, source=source, max_steps=max_steps, device=device, beta=beta,
                sample_size=sample_size, val_split=val_split, run_id=run_id,
                should_stop=stop_event.is_set, lr=lr, warmup_steps=warmup_steps, grad_clip=grad_clip,
            )
        except Exception:
            pass  # already recorded as meta.status == "error" by run_dpo itself
        finally:
            with _lock:
                _stop_events.pop(run_id, None)

    threading.Thread(target=_run, daemon=True, name=f"dpo-{run_id}").start()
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
    """Reshapes train_dpo.train_dpo's sparse per-cadence JSONL records (loss+lr+grad_norm+
    reward_margin every log_every steps; val_loss+val_acc every eval_interval steps) into the
    frontend's one-record-per-point shape - same forward-fill approach train_service.py's
    _read_points uses for valLoss, applied here to both valLoss and valAcc since both are only
    ever logged at the sparser eval cadence."""
    path = registry.run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return []

    last_val_loss = None
    last_val_acc = None
    points = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if "val_loss" in rec:
            last_val_loss = rec["val_loss"]
            last_val_acc = rec.get("val_acc")
            continue
        points.append({
            "step": rec["step"], "loss": rec["loss"], "valLoss": last_val_loss, "valAcc": last_val_acc,
            "lr": rec.get("lr"), "gradNorm": rec.get("grad_norm"), "rewardMargin": rec.get("reward_margin"),
        })
    return points
