"""Supervised fine-tuning (SFT) for card generation: starting from an already-pretrained GPT
checkpoint (train.py's run_pretrain), continue training it on (prompt, completion) pairs built
from the mtg-cards index - prompt = a short structured rendering of a card's attributes (mana
cost, type, colors, keywords), completion = that card's oracle text. The model learns to go
attributes -> plausible card text, which is exactly what generate_card below asks it to do at
inference time, just with user-chosen attributes instead of a real card's.

The model never predicts the card's name - it isn't in the prompt, and it isn't in the
completion either (see _card_completion). Naming is a separate, non-neural, later pipeline
stage (namegen.py, a character-level Markov generator bucketed by type/theme), called by
generate_card after the text model has produced its output. This also means every self-
reference the real card's own name would otherwise leave in its oracle text (cardnames.
anonymize_self_references' {self} masking) isn't just a memorization mitigation anymore - it's
load-bearing, since the model has no input anywhere that tells it what name to use there.

Where this differs from train_dpo.py (this project's other post-pretraining fine-tune, built for
a different purpose - preference alignment): DPO nudges relative preferences between two
candidate responses using a frozen reference copy of the policy; this is plain supervised
next-token prediction on (prompt, completion) pairs, using GPT.forward's own built-in
ignore_index=-100 prompt-masking - so there's no reference-model copy, no sequence_logp, no
margin loss, just the same masked cross-entropy GPT.forward already computes internally. The
tokenize/pad/batch shape below still mirrors train_dpo.py's _encode_example/_pad_dpo_batch/
get_dpo_batch exactly (one example per row here, not a chosen/rejected pair).

card_generation is the first purpose in this project with real data to fine-tune on: unlike
game_state/deck_building (train.py's own docstring: "needs a labeled dataset that doesn't exist
yet"), every card already IS a labeled (attributes -> text) example - no new data collection
needed, just a different view of the corpus already ingested.

    python -m mtg_rag sft --parent-run gen-pretrain-20261213-061813-557228 --steps 200
"""
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from elasticsearch import helpers
from torch.nn import functional as F

from . import cardnames, namegen, registry
from .config import CARDS_INDEX
from .es import client
from .models.gpt import GPT, GPTConfig
from .tokenizer import CharTokenizer
from .train import configure_optimizer, lr_at_step, pick_device, pick_dtype

# ---------- prompt/completion: attributes -> card text ----------


def _card_prompt(mana_cost="", type_line="", colors=(), keywords=()):
    """Renders a fixed template from whatever attributes are given - the exact same template is
    used both when building training examples from real cards (iter_sft_examples) and when a
    user requests a generated card (generate_card), so the model always sees the same prompt
    shape it was trained on. Missing/empty fields render as an explicit "any"/"colorless"/"none"
    rather than an empty line, so the model learns a consistent template regardless of which
    attributes a caller happened to specify."""
    return (
        "Generate a Magic: The Gathering card.\n"
        f"Mana cost: {mana_cost or 'any'}\n"
        f"Type: {type_line or 'any'}\n"
        f"Colors: {', '.join(colors) or 'colorless'}\n"
        f"Keywords: {', '.join(keywords) or 'none'}\n"
        "\n"
        "Card:\n"
    )


def _card_completion(name, oracle_text):
    """Oracle text alone, with the card's own name masked out (cardnames.
    anonymize_self_references) - the model is never given or asked to produce `name`, so every
    occurrence of it in the real text has to become the literal "{self}" token instead, same
    reasoning train_embed.py's _card_pair documents for its own (different) task. At generation
    time, namegen.generate_name (not the model) supplies the name generate_card substitutes
    back in for every "{self}" in the model's output."""
    return cardnames.anonymize_self_references(name, oracle_text)


def iter_sft_examples(es):
    """Yields (prompt, completion) pairs, one per card with non-empty oracle text."""
    fields = ["name", "mana_cost", "type_line", "colors", "keywords", "oracle_text"]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        src = hit["_source"]
        name, oracle_text = src.get("name", ""), src.get("oracle_text", "")
        if not name or not oracle_text:
            continue
        prompt = _card_prompt(src.get("mana_cost", ""), src.get("type_line", ""), src.get("colors", []), src.get("keywords", []))
        yield prompt, _card_completion(name, oracle_text)


def build_sft_examples(source_es=None, sample_size=None):
    es = source_es or client()
    examples = iter_sft_examples(es)
    if sample_size is not None:
        examples = (p for i, p in enumerate(examples) if i < sample_size)
    return list(examples)


def build_masked_sft_examples(jsonl_path, sample_size=None):
    """Reads datagen/card_masking.py's output: one JSON object per line with "prompt",
    "completion", and "missing_spans" (see that module's docstring). Returns a list of
    (prompt, completion, missing_spans) triples - the shape run_sft below feeds to
    _encode_masked_example instead of _encode_example."""
    import json

    path = Path(jsonl_path)
    if not path.exists():
        raise ValueError(f"no masked dataset at {jsonl_path!r} - run `python -m datagen.card_masking` first")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append((row["prompt"], row["completion"], [tuple(s) for s in row["missing_spans"]]))
        if sample_size is not None and len(rows) >= sample_size:
            break
    return rows


# ---------- tokenize + pad: (prompt, completion) -> (ids, labels) with the SFT -100 mask ----------
#
# Mirrors train_dpo.py's _encode_example/_pad_dpo_batch/get_dpo_batch exactly (same ignore_index
# convention, same "right-padding a causal model is free" reasoning - see that module for why),
# just for one example per row instead of a chosen/rejected pair.


def _encode_example(tokenizer, prompt, completion, block_size):
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    ids = (prompt_ids + completion_ids)[:block_size]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:block_size]
    return ids, labels


def _encode_masked_example(tokenizer, prompt, completion, reveal_spans, block_size):
    """Like _encode_example, but the completion's loss is further restricted to the character
    ranges in `reveal_spans` - every other completion position stays -100 even though it's part
    of the completion text. This is what datagen/card_masking.py's examples need and
    _encode_example alone can't give them: that script's completion is the *entire* card
    (every field, not just the ones that were missing), so a plain prompt/completion split
    would dilute the loss across fields the model was already given - see that module's
    docstring, issue 1. CharTokenizer is character-level (mtg_rag/tokenizer.py), so a character
    offset *is* a token offset for the completion text - no tokenizer-aware alignment needed."""
    prompt_ids = tokenizer.encode(prompt)
    completion_ids = tokenizer.encode(completion)
    revealed = bytearray(len(completion))
    for start, end in reveal_spans:
        for i in range(max(0, start), min(end, len(revealed))):
            revealed[i] = 1
    completion_labels = [cid if revealed[i] else -100 for i, cid in enumerate(completion_ids)]
    ids = (prompt_ids + completion_ids)[:block_size]
    labels = ([-100] * len(prompt_ids) + completion_labels)[:block_size]
    return ids, labels


def _pad_sft_batch(examples, block_size, device):
    ids = torch.zeros(len(examples), block_size, dtype=torch.long)
    labels = torch.full((len(examples), block_size), -100, dtype=torch.long)
    for i, (row_ids, row_labels) in enumerate(examples):
        n = len(row_ids)
        if n:
            ids[i, :n] = torch.tensor(row_ids, dtype=torch.long)
            labels[i, :n] = torch.tensor(row_labels, dtype=torch.long)
    if device.type == "cuda":
        ids = ids.pin_memory().to(device, non_blocking=True)
        labels = labels.pin_memory().to(device, non_blocking=True)
    else:
        ids, labels = ids.to(device), labels.to(device)
    return ids, labels


def get_sft_batch(encoded, block_size, batch_size, device):
    ix = torch.randint(len(encoded), (batch_size,)).tolist()
    return _pad_sft_batch([encoded[i] for i in ix], block_size, device)


# ---------- eval ----------


@torch.no_grad()
def evaluate_sft(model, val_encoded, cfg, eval_iters=20):
    """Mirrors train.py's evaluate(): model.eval() for the duration, @torch.no_grad() since
    nothing here calls .backward()."""
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        ids, labels = get_sft_batch(val_encoded, cfg.block_size, cfg.batch_size, cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
            _, loss = model(ids, labels)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


# ---------- the training loop ----------


@dataclass
class SftTrainConfig:
    """Mirrors train.TrainConfig/train_dpo.DpoTrainConfig's device/dtype/optimizer/schedule/
    grad-accum knobs. lr sits between pretraining's 3e-4 and DPO's 1e-5: fine-tuning toward a
    genuinely new behavior (attributes -> text) is a bigger change than DPO's preference nudge,
    but this still starts from an already-trained policy, not from scratch."""

    batch_size: int = 16
    block_size: int = 256
    max_steps: int = 200
    grad_accum_steps: int = 1
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_iters: int = 20
    device: torch.device = field(default_factory=lambda: pick_device("auto"))
    dtype: torch.dtype = None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = pick_dtype(self.device)


def train_sft(model, train_encoded, val_encoded, cfg, run_id=None, log_every=10, should_stop=None):
    """Mirrors train.py's train() almost line for line (grad accumulation, GradScaler, the
    warmup+cosine LR schedule, grad clipping, periodic registry logging, cooperative should_stop
    cancellation). The only real difference: model(ids, labels) IS the loss here - GPT.forward's
    own ignore_index=-100 masking already does exactly what SFT needs, so unlike train_dpo.py
    there's no separate loss function to call."""
    model.to(cfg.device)
    opt = configure_optimizer(model, cfg.weight_decay, cfg.lr)
    scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))

    model.train()
    t0 = time.time()
    for step in range(cfg.max_steps):
        if should_stop is not None and should_stop():
            break
        lr = lr_at_step(
            step, max_lr=cfg.lr, warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps, min_lr_ratio=cfg.min_lr_ratio,
        )
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            ids, labels = get_sft_batch(train_encoded, cfg.block_size, cfg.batch_size, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                _, loss = model(ids, labels)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        if run_id and step % log_every == 0:
            registry.append_metric(run_id, {"step": step, "loss": accum_loss, "lr": lr, "elapsed_s": time.time() - t0})

        is_last = step == cfg.max_steps - 1
        if (step + 1) % cfg.eval_interval == 0 or is_last:
            val_loss = evaluate_sft(model, val_encoded, cfg, eval_iters=cfg.eval_iters)
            if run_id:
                registry.append_metric(run_id, {"step": step, "val_loss": val_loss})

    return model


# ---------- orchestration: load parent checkpoint -> fine-tune -> save ----------


def _load_checkpoint(run):
    """run: a registry.load_run(...) result. Returns (model, tokenizer) - shared by run_sft's
    parent-loading and generate_card's own checkpoint loading."""
    tokenizer = CharTokenizer.load(Path(run["tokenizer"]["path"]))
    gcfg = GPTConfig(**run["arch"])
    model = GPT(gcfg)
    model.load_state_dict(torch.load(run["checkpoint_path"], map_location="cpu"))
    return model, tokenizer


def run_sft(
    parent_run_id, sample_size=None, batch_size=16, val_split=0.1, max_steps=200,
    device="auto", run_id=None, should_stop=None, lr=None, warmup_steps=None, grad_clip=None,
    masked_jsonl_path=None,
):
    """End to end: load a completed gen-pretrain run's checkpoint, fine-tune it on (attributes,
    card text) pairs from mtg-cards, save a new run under kind="gen-sft" with parent_run_id
    lineage. Mirrors train_dpo.py's run_dpo shape exactly (same parent validation, same
    mint->save-running->try/except->save-final pattern).

    masked_jsonl_path, if given, trains on datagen/card_masking.py's output instead of the
    original fixed-template (mana_cost/type/colors/keywords -> oracle_text) examples -
    build_masked_sft_examples + _encode_masked_example replace build_sft_examples +
    _encode_example for this run; everything else (the training loop, checkpoint saving) is
    unchanged, per that script's docstring's "no training-loop changes needed" claim."""
    parent = registry.load_run(parent_run_id)
    if parent is None:
        raise ValueError(f"no run found: {parent_run_id!r}")
    if parent["meta"].get("status") != "completed":
        raise ValueError(
            f"parent run {parent_run_id!r} has status {parent['meta'].get('status')!r}, not 'completed' - "
            "SFT needs a finished pretraining checkpoint to start from."
        )
    if parent["meta"].get("kind") != "gen-pretrain":
        raise ValueError(f"parent run {parent_run_id!r} is a {parent['meta'].get('kind')!r} run, not 'gen-pretrain'")
    if parent["checkpoint_path"] is None or parent["arch"] is None:
        raise ValueError(f"parent run {parent_run_id!r} is missing its checkpoint or arch.json")
    if parent["tokenizer"] is None:
        raise ValueError(f"parent run {parent_run_id!r} has no recorded tokenizer")

    run_id = run_id or registry.new_run_id("gen-sft")
    meta = {
        "kind": "gen-sft", "purpose": "card_generation", "status": "running",
        "parent_run_id": parent_run_id, "device": device,
    }
    registry.save_run(run_id, meta=meta)

    try:
        # Loaded by reference, never rebuilt - the loaded checkpoint's embedding table was
        # trained against this exact id assignment (same reasoning run_dpo documents).
        model, tokenizer = _load_checkpoint(parent)
        block_size = model.config.block_size

        if masked_jsonl_path:
            examples = build_masked_sft_examples(masked_jsonl_path, sample_size=sample_size)
            encode_one = lambda row: _encode_masked_example(tokenizer, row[0], row[1], row[2], block_size)
        else:
            examples = build_sft_examples(sample_size=sample_size)
            encode_one = lambda row: _encode_example(tokenizer, row[0], row[1], block_size)
        if len(examples) < 20:
            raise RuntimeError(
                f"only {len(examples)} SFT examples - is Elasticsearch ingested? See README's ingest commands."
            )
        shuffled = examples[:]
        random.Random(0).shuffle(shuffled)
        split = int((1 - val_split) * len(shuffled))
        train_examples, val_examples = shuffled[:split], shuffled[split:]

        def encode(rows):
            return [encode_one(row) for row in rows]

        train_encoded, val_encoded = encode(train_examples), encode(val_examples)

        overrides = {"lr": lr, "warmup_steps": warmup_steps, "grad_clip": grad_clip}
        cfg = SftTrainConfig(
            block_size=block_size, batch_size=batch_size, max_steps=max_steps, device=pick_device(device),
            **{k: v for k, v in overrides.items() if v is not None},
        )
        train_sft(model, train_encoded, val_encoded, cfg, run_id=run_id, should_stop=should_stop)
        final_status = "stopped" if (should_stop and should_stop()) else "completed"

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            tmp_path = Path(f.name)
        torch.save(model.state_dict(), tmp_path)
        try:
            registry.save_run(
                run_id,
                meta={**meta, "status": final_status, "device": str(cfg.device)},
                arch=parent["arch"],
                train={
                    "max_steps": max_steps, "lr": cfg.lr, "batch_size": cfg.batch_size, "val_split": val_split,
                },
                tokenizer_ref=parent["tokenizer"],
                checkpoint_path=tmp_path,
            )
        finally:
            tmp_path.unlink()
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    return run_id


@torch.no_grad()
def generate_card(run_id, mana_cost="", type_line="", colors=(), keywords=()):
    """Loads a completed gen-sft run's checkpoint and generates one card from the given
    attributes. The first project code path that loads a checkpoint to answer a live request
    rather than just training one - ask.py's game_state/deck_building routes still just report
    "no trained model" today, since no inference wiring exists for them yet; this is scoped to
    card_generation only, not a retrofit of those two.

    The model only produces oracle text (with "{self}" standing in for the card's own name,
    wherever the real card would have referenced itself). The name itself comes from
    namegen.generate_name - a separate, non-neural generator - conditioned on the same
    type_line/keywords/colors the caller asked for, not on anything the text model produced.
    This keeps the external contract identical to before ({"name", "oracle_text"}); only how
    `name` gets produced has changed."""
    run = registry.load_run(run_id)
    if run is None:
        raise ValueError(f"no run found: {run_id!r}")
    if run["meta"].get("status") != "completed" or run["meta"].get("kind") != "gen-sft":
        raise ValueError(f"run {run_id!r} is not a completed gen-sft run")

    model, tokenizer = _load_checkpoint(run)
    device = pick_device("auto")
    model.to(device)
    model.eval()

    prompt = _card_prompt(mana_cost, type_line, colors, keywords)
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    with torch.autocast(device_type=device.type, dtype=pick_dtype(device)):
        out = model.generate(idx, max_new_tokens=200, temperature=0.8, top_k=20)
    decoded = tokenizer.decode(out[0].tolist())
    oracle_text_raw = decoded[len(prompt):].strip()

    name = namegen.generate_name(type_line, keywords=keywords, colors=colors)
    oracle_text = oracle_text_raw.replace("{self}", name).strip()
    return {"name": name, "oracle_text": oracle_text}
