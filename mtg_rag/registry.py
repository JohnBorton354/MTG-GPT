"""Filesystem-based registry for trained model runs: runs/<kind>-<timestamp>/.

No torch import here on purpose: this module only manages run metadata and file layout.
Training code (Phase 3+) decides what bytes go into checkpoint.pt and how to load them
back into an actual model; this module just gives it a place to put them and a way to
list/find them again later.

Each run directory holds a handful of JSON files plus a checkpoint blob:

    runs/gen-sft-20261211-091500-123456/
        meta.json        {"run_id", "kind", "purpose", "parent_run_id", "status", ...}
        arch.json        architecture config, if given
        train.json       training strategy/hyperparams, if given
        tokenizer.json   pointer/hash to the shared tokenizer artifact, if given
        metrics.jsonl     one JSON line per logged training step
        checkpoint.pt     the model weights (copied in from wherever training wrote them)
"""
import json
import shutil
from datetime import datetime, timezone

from .config import RUNS_DIR

KINDS = ("embed", "gen-pretrain", "gen-sft", "gen-dpo", "gen-lora")


def new_run_id(kind):
    if kind not in KINDS:
        raise ValueError(f"unknown run kind: {kind!r} (expected one of {KINDS})")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return f"{kind}-{stamp}"


def run_dir(run_id):
    return RUNS_DIR / run_id


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_run(run_id, *, meta, arch=None, train=None, tokenizer_ref=None, checkpoint_path=None, checkpoint_dir=None):
    """meta/arch/train/tokenizer_ref: plain dicts, written as-is when given.
    checkpoint_path: an existing file training code already wrote (e.g. via torch.save);
    it's copied in as checkpoint.pt. checkpoint_dir: an existing directory (peft's own
    save_pretrained output - adapter_config.json + adapter_model.safetensors, not one file);
    copied in as a checkpoint/ subdirectory, replacing whatever was there before. A run only
    ever uses one of the two - gen-lora runs use checkpoint_dir, every other kind uses
    checkpoint_path."""
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)

    meta = dict(meta)
    meta.setdefault("run_id", run_id)
    _write_json(d / "meta.json", meta)
    if arch is not None:
        _write_json(d / "arch.json", arch)
    if train is not None:
        _write_json(d / "train.json", train)
    if tokenizer_ref is not None:
        _write_json(d / "tokenizer.json", tokenizer_ref)
    if checkpoint_path is not None:
        shutil.copyfile(checkpoint_path, d / "checkpoint.pt")
    if checkpoint_dir is not None:
        dest = d / "checkpoint"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(checkpoint_dir, dest)
    return d


def append_metric(run_id, record):
    """Append one JSON line to a run's metrics.jsonl (e.g. {"step": 10, "loss": 4.21})."""
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_run(run_id):
    """Returns the run's metadata/config files bundled into one dict, plus the checkpoint
    path/dir (not its contents — Phase 3+'s model-loading code decides how to load that)."""
    d = run_dir(run_id)
    if not (d / "meta.json").exists():
        return None
    return {
        "meta": _read_json(d / "meta.json"),
        "arch": _read_json(d / "arch.json"),
        "train": _read_json(d / "train.json"),
        "tokenizer": _read_json(d / "tokenizer.json"),
        "checkpoint_path": d / "checkpoint.pt" if (d / "checkpoint.pt").exists() else None,
        "checkpoint_dir": d / "checkpoint" if (d / "checkpoint").exists() else None,
    }


def list_runs(kind=None, purpose=None):
    if not RUNS_DIR.exists():
        return []
    out = []
    for d in sorted(RUNS_DIR.iterdir()):
        meta = _read_json(d / "meta.json")
        if meta is None:
            continue
        if kind and meta.get("kind") != kind:
            continue
        if purpose and meta.get("purpose") != purpose:
            continue
        out.append(meta)
    return out


def latest_run(kind=None, purpose=None):
    runs = list_runs(kind=kind, purpose=purpose)
    return runs[-1]["run_id"] if runs else None


# ---------- resumable pause/resume snapshots ----------
#
# A separate concern from the final checkpoint.pt/checkpoint/ above: these are periodic,
# full-fidelity snapshots (model + optimizer + scheduler/scaler + RNG state + step) taken while
# a run is still in progress, so a "paused" run can continue from exactly where it left off
# rather than just from its weights. Pure filesystem helpers only - no torch import here either;
# train.py/lora_train.py decide what actually goes inside each step-N/ directory.


def resume_dir(run_id):
    return run_dir(run_id) / "resume"


def resume_step_dir(run_id, step):
    return resume_dir(run_id) / f"step-{step}"


def list_resume_steps(run_id):
    d = resume_dir(run_id)
    if not d.exists():
        return []
    steps = []
    for p in d.iterdir():
        if p.is_dir() and p.name.startswith("step-"):
            try:
                steps.append(int(p.name[len("step-"):]))
            except ValueError:
                continue
    return sorted(steps)


def latest_resume_step(run_id):
    steps = list_resume_steps(run_id)
    return steps[-1] if steps else None


def prune_resume_checkpoints(run_id, keep_last):
    """Deletes every resume snapshot except the keep_last most recent (by step). keep_last=0
    deletes all of them - used once a run reaches a terminal, non-resumable status
    (completed/stopped), since no snapshot will ever be resumed from again."""
    steps = list_resume_steps(run_id)
    doomed = steps if keep_last <= 0 else steps[:-keep_last]
    for step in doomed:
        shutil.rmtree(resume_step_dir(run_id, step), ignore_errors=True)
