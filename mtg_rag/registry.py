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

KINDS = ("embed", "gen-pretrain", "gen-sft")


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


def save_run(run_id, *, meta, arch=None, train=None, tokenizer_ref=None, checkpoint_path=None):
    """meta/arch/train/tokenizer_ref: plain dicts, written as-is when given.
    checkpoint_path: an existing file training code already wrote (e.g. via torch.save);
    it's copied in as checkpoint.pt."""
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
    return d


def append_metric(run_id, record):
    """Append one JSON line to a run's metrics.jsonl (e.g. {"step": 10, "loss": 4.21})."""
    d = run_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def load_run(run_id):
    """Returns the run's metadata/config files bundled into one dict, plus the checkpoint
    path (not its contents — Phase 3+'s model-loading code decides how to load that)."""
    d = run_dir(run_id)
    if not (d / "meta.json").exists():
        return None
    return {
        "meta": _read_json(d / "meta.json"),
        "arch": _read_json(d / "arch.json"),
        "train": _read_json(d / "train.json"),
        "tokenizer": _read_json(d / "tokenizer.json"),
        "checkpoint_path": d / "checkpoint.pt" if (d / "checkpoint.pt").exists() else None,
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
