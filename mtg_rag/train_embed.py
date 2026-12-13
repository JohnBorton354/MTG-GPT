"""Contrastive pretraining loop for the bidirectional encoder in models/encoder.py (Phase 5 -
see that file and models/gpt.py's module docstrings for how this differs from GPT pretraining).

Where GPT pretraining (train.py) treats the whole corpus as one long token stream and predicts
the next character, this trains on discrete (anchor, positive) PAIRS - a short "name-like" view
of a card/rule on one side, its (self-reference-masked) body text on the other - and pulls each
pair's two embeddings together while pushing every other pair in the same batch apart
(info_nce_loss below). No labels beyond "these two texts describe the same card/rule" are
needed, so this stays self-supervised in the same spirit as GPT pretraining, just with a
different objective and a different notion of what one training example even is.

This file deliberately reuses train.py's device/precision/optimizer/schedule helpers rather than
reimplementing them - none of configure_optimizer, lr_at_step, pick_device, or pick_dtype care
what kind of model or loss they're attached to.

    python -m mtg_rag train-embed --tier nano --steps 200 --source both
"""
import itertools
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from elasticsearch import helpers
from torch.nn import functional as F

from . import cardnames, registry
from .config import CARDS_INDEX, RULES_INDEX
from .es import client
from .models.encoder import ENCODER_PRESETS, Encoder, EncoderConfig
from .train import (
    _shared_tokenizer_path,
    configure_optimizer,
    get_or_build_tokenizer,
    lr_at_step,
    pick_device,
    pick_dtype,
)

# ---------- pairs: anchor (name/title side) vs. positive (body side) ----------
#
# The anchor is deliberately short and name-bearing; the positive is the longer body text with
# the card/rule's own name masked out of it (cardnames.anonymize_self_references). Without that
# masking, the easiest way to pull an (anchor, positive) pair together would be matching on the
# name leaking into both sides, rather than learning anything that generalizes from a name-like
# query to the right body text - the same shortcut-learning concern train.py's iter_card_texts
# raises for GPT pretraining, applied here to the side of the pair where it actually matters:
# masking the anchor too would make no sense (the anchor's entire job IS to be the name-bearing
# side the model has to generalize beyond), so only the positive side ever gets masked.


def _card_pair(name, type_line, oracle_text, rulings):
    """Builds one (anchor, positive) pair from a single card's fields: the anchor is the short
    "Name. Type line" view, the positive is its oracle text + rulings with the card's own name
    masked out (see the module docstring above for why only this side gets masked)."""
    anchor = f"{name}. {type_line}".strip()
    body = " ".join([oracle_text, *rulings]).strip()
    positive = cardnames.anonymize_self_references(name, body).strip()
    return anchor, positive


def _rule_pair(title, text):
    """cardnames.anonymize_self_references was written for card names, but its word-boundary
    regex match works just as well against a rule's own title - rule bodies frequently restate
    their own keyword verbatim (e.g. rule 702.19's text contains the word "Trample"), the same
    leak risk _card_pair guards against."""
    return title.strip(), cardnames.anonymize_self_references(title, text).strip()


def iter_card_pairs(es):
    """Yields one (anchor, positive) pair per card in the cards index (see _card_pair), skipping
    any card missing a name or whose anchor/positive text ends up empty after stripping."""
    fields = ["name", "type_line", "oracle_text", "rulings"]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        src = hit["_source"]
        name = src.get("name", "")
        if not name:
            continue
        anchor, positive = _card_pair(name, src.get("type_line", ""), src.get("oracle_text", ""), src.get("rulings", []))
        if anchor and positive:
            yield anchor, positive


def iter_rule_pairs(es):
    """Yields one (anchor, positive) pair per rule/glossary entry in the rules index (see
    _rule_pair), skipping any entry missing a title or body text."""
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=RULES_INDEX, query=query, source=["title", "text"]):
        src = hit["_source"]
        title, text = src.get("title", ""), src.get("text", "")
        if not title or not text:
            continue
        anchor, positive = _rule_pair(title, text)
        if anchor and positive:
            yield anchor, positive


def build_pairs(source="both", es=None, sample_size=None):
    """Same source/sample_size contract as train.py's build_corpus (source: 'mtg-rules' |
    'mtg-cards' | 'both'), but returns a materialized list[tuple[str, str]] rather than one
    joined string - pairs need their per-example boundaries preserved for shuffling and batching,
    unlike GPT pretraining's single continuous token stream."""
    es = es or client()
    gens = []
    if source in ("mtg-rules", "both"):
        gens.append(iter_rule_pairs(es))
    if source in ("mtg-cards", "both"):
        gens.append(iter_card_pairs(es))
    pairs = itertools.chain(*gens)
    if sample_size is not None:
        pairs = itertools.islice(pairs, sample_size)
    return list(pairs)


# ---------- batching with padding ----------
#
# Unlike train.py's get_batch (random fixed-length crops out of one continuous stream - every
# position in every row is "real" by construction), each pair here is an independent, variably-
# long piece of text, so batching needs real padding plus a mask recording which positions in
# each row are real vs. filler - see models/encoder.py's Encoder.forward for how that mask is
# used (both to keep attention from reading padding as a key, and to exclude padding from the
# final pooled vector).


def _pad_batch(id_lists, block_size, device):
    """id_lists: a list of token-id lists (already tokenizer.encode()'d), of varying length.
    Pads every row up to block_size with id 0 - an arbitrary filler, not a reserved PAD token;
    CharTokenizer has no special-token concept, and giving it one here would change vocab_size
    for the one shared tokenizer.json GPT runs also depend on. This is safe only because padded
    positions are excluded both from attention (the mask below) and from pooling (Encoder.
    forward) - id 0 is never actually "read" as if it meant something. Longer rows are
    truncated to block_size rather than erroring, same spirit as GPT's sliding-context-window
    truncation in GPT.generate."""
    ids = torch.zeros(len(id_lists), block_size, dtype=torch.long)
    mask = torch.zeros(len(id_lists), block_size, dtype=torch.bool)
    for i, row in enumerate(id_lists):
        row = row[:block_size]
        n = len(row)
        if n:
            ids[i, :n] = torch.tensor(row, dtype=torch.long)
        mask[i, :n] = True
    if device.type == "cuda":
        ids = ids.pin_memory().to(device, non_blocking=True)
        mask = mask.pin_memory().to(device, non_blocking=True)
    else:
        ids, mask = ids.to(device), mask.to(device)
    return ids, mask


def get_pair_batch(pairs_ids, block_size, batch_size, device):
    """pairs_ids: list of (anchor_ids, positive_ids) tuples, already tokenized. Samples
    batch_size random pairs (same random-crop-per-step style as get_batch, no epoch structure -
    every step draws a fresh random subset rather than working through a fixed shuffled order),
    and pads the anchor side and the positive side independently. Both sides are gathered using
    the SAME random indices, so row i of the anchor batch and row i of the positive batch are
    always each other's true match - that alignment is what info_nce_loss's diagonal relies on.
    """
    ix = torch.randint(len(pairs_ids), (batch_size,)).tolist()
    anchor_ids = [pairs_ids[i][0] for i in ix]
    positive_ids = [pairs_ids[i][1] for i in ix]
    return _pad_batch(anchor_ids, block_size, device), _pad_batch(positive_ids, block_size, device)


# ---------- the contrastive loss ----------


def info_nce_loss(anchor_emb, positive_emb, temperature=0.07):
    """InfoNCE / NT-Xent over in-batch negatives: for each anchor, its own positive (same row
    index) is the one "correct" match among every positive in the batch; every other row's
    positive serves as a negative, for free, with no extra data needed - this is where a bigger
    batch_size directly helps (more negatives per step) in a way GPT pretraining's batch_size
    doesn't.

    F.normalize(..., dim=-1) scales each embedding to unit length, so the dot product below is
    exactly cosine similarity, not a magnitude-sensitive raw dot product. Dividing by temperature
    sharpens the similarity distribution before the softmax inside cross_entropy - a small
    temperature (0.07 is the common default from SimCLR/CLIP-style setups) makes the loss punish
    near-ties between the true match and a close negative much harder than a large temperature
    would.

    Symmetric (anchor->positive AND positive->anchor, averaged): anchor and positive are
    structurally different views here (a short name-like string vs. a long body text), unlike
    SimCSE's same-text-twice setup - so training only the anchor->positive direction would never
    teach the model anything about going the other way. This mirrors CLIP's use of a symmetric
    loss for exactly this kind of two-different-views pairing (there, image<->text; here,
    name-view<->body-view). The full (B, B) similarity matrix is already computed either way, so
    the second direction (its transpose) costs nothing extra.
    """
    a = F.normalize(anchor_emb, dim=-1)
    p = F.normalize(positive_emb, dim=-1)
    sim = a @ p.T / temperature  # (B, B): sim[i, j] = cosine(anchor_i, positive_j) / temperature
    labels = torch.arange(sim.size(0), device=sim.device)  # row i's correct column is i itself
    loss_anchor_to_positive = F.cross_entropy(sim, labels)
    loss_positive_to_anchor = F.cross_entropy(sim.T, labels)
    return 0.5 * (loss_anchor_to_positive + loss_positive_to_anchor)


# ---------- eval ----------


@torch.no_grad()
def evaluate_embed(model, pairs_ids, cfg, eval_iters=20):
    """Mirrors train.py's evaluate(): model.eval() for the duration (flips off Dropout),
    @torch.no_grad() since nothing here ever calls .backward(). Alongside val_loss, also reports
    val_acc - the fraction of this eval batch where each anchor's own positive was the single
    highest-similarity match (sim.argmax(dim=1) == its own row index) - a free, more intuitive
    companion number to the raw contrastive loss, read directly off the same similarity matrix
    the loss itself is computed from."""
    model.eval()
    losses = torch.zeros(eval_iters)
    accs = torch.zeros(eval_iters)
    for i in range(eval_iters):
        (a_ids, a_mask), (p_ids, p_mask) = get_pair_batch(pairs_ids, cfg.block_size, cfg.batch_size, cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
            a_emb = model(a_ids, attention_mask=a_mask)
            p_emb = model(p_ids, attention_mask=p_mask)
            loss = info_nce_loss(a_emb, p_emb, temperature=cfg.temperature)
        sim = F.normalize(a_emb, dim=-1) @ F.normalize(p_emb, dim=-1).T
        labels = torch.arange(sim.size(0), device=sim.device)
        accs[i] = (sim.argmax(dim=1) == labels).float().mean().item()
        losses[i] = loss.item()
    model.train()
    return losses.mean().item(), accs.mean().item()


@torch.no_grad()
def sanity_check(model, tokenizer, pairs, device):
    """pairs: a small list of (anchor_text, positive_text) RAW strings, held out from training.
    Embeds every anchor and every positive in one small batch each, then checks how often each
    anchor's true positive is the single closest match (highest cosine similarity) among every
    positive in this set.

    This is intentionally not described anywhere as a retrieval-quality measurement: n is tiny
    (a few dozen at most), the corpus this model trained on is a few thousand short texts at
    most, and the model itself is a few-million-parameter encoder trained for a couple hundred
    steps. What it DOES honestly show is whether the model learned anything that generalizes
    beyond the training batch it last saw, versus producing embeddings no better than chance
    (1/n) on examples it never backpropagated through.
    """
    model.eval()
    anchor_ids = [tokenizer.encode(a) for a, _ in pairs]
    positive_ids = [tokenizer.encode(p) for _, p in pairs]
    block_size = model.config.block_size
    a_ids, a_mask = _pad_batch(anchor_ids, block_size, device)
    p_ids, p_mask = _pad_batch(positive_ids, block_size, device)
    a_emb = model(a_ids, attention_mask=a_mask)
    p_emb = model(p_ids, attention_mask=p_mask)
    sim = F.normalize(a_emb, dim=-1) @ F.normalize(p_emb, dim=-1).T
    labels = torch.arange(sim.size(0), device=sim.device)
    top1 = (sim.argmax(dim=1) == labels).float().mean().item()
    model.train()
    return top1


# ---------- the training loop ----------


@dataclass
class EmbedTrainConfig:
    """train.TrainConfig's counterpart for contrastive training: same device/dtype/optimizer/
    schedule/grad-accum knobs (see that class's docstring), plus temperature for info_nce_loss
    and block_size defaulting much smaller (64 vs. 256) since an encoder input is one short
    card/rule text, not a crop of a long concatenated corpus - see models/encoder.py's
    ENCODER_PRESETS comment for why."""

    batch_size: int = 32
    block_size: int = 64
    max_steps: int = 200
    grad_accum_steps: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_iters: int = 20
    temperature: float = 0.07
    device: torch.device = field(default_factory=lambda: pick_device("auto"))
    dtype: torch.dtype = None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = pick_dtype(self.device)


def train_embed(model, train_pairs_ids, val_pairs_ids, cfg, run_id=None, log_every=10, should_stop=None):
    """Mirrors train.py's train() almost line for line (grad accumulation, GradScaler, the
    hand-rolled warmup+cosine LR schedule, grad clipping, periodic registry logging, cooperative
    should_stop cancellation) - the only real difference is what happens inside the grad_accum
    inner loop: two forward passes through the SAME model (Siamese - shared weights, not two
    separate encoders) to get an anchor embedding and a positive embedding, then info_nce_loss
    instead of the model computing its own loss internally the way GPT.forward does."""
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
            (a_ids, a_mask), (p_ids, p_mask) = get_pair_batch(train_pairs_ids, cfg.block_size, cfg.batch_size, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                a_emb = model(a_ids, attention_mask=a_mask)
                p_emb = model(p_ids, attention_mask=p_mask)
                loss = info_nce_loss(a_emb, p_emb, temperature=cfg.temperature)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        if run_id and step % log_every == 0:
            registry.append_metric(
                run_id, {"step": step, "loss": accum_loss, "lr": lr, "elapsed_s": time.time() - t0}
            )

        is_last = step == cfg.max_steps - 1
        if (step + 1) % cfg.eval_interval == 0 or is_last:
            val_loss, val_acc = evaluate_embed(model, val_pairs_ids, cfg, eval_iters=cfg.eval_iters)
            if run_id:
                registry.append_metric(run_id, {"step": step, "val_loss": val_loss, "val_acc": val_acc})

    return model


# ---------- orchestration: pairs -> tokens -> model -> registry ----------


def run_embed_pretrain(
    tier="nano", source="both", max_steps=200, device="auto",
    sample_size=None, val_split=0.1, run_id=None, should_stop=None,
):
    """End to end: pull (anchor, positive) pairs from Elasticsearch, tokenize them, build an
    Encoder at the given ENCODER_PRESETS tier, train it contrastively, run a small honest sanity
    check, and save a run to the registry under kind="embed". Mirrors train.py's run_pretrain
    shape exactly (mint run_id -> save a "running" meta immediately -> try/except wrapping the
    whole body so a failure still gets recorded as status="error" -> save the final checkpoint).
    """
    run_id = run_id or registry.new_run_id("embed")
    meta = {"kind": "embed", "status": "running", "tier": tier, "source": source, "device": device}
    registry.save_run(run_id, meta=meta)

    try:
        pairs = build_pairs(source=source, sample_size=sample_size)
        if len(pairs) < 20:
            raise RuntimeError(
                f"only {len(pairs)} pairs from source={source!r} - is Elasticsearch ingested? "
                "See README's ingest commands."
            )

        # Pairs are discrete examples, not one continuous stream, so the train/val split is a
        # seeded random shuffle (reproducible across runs) rather than train.py's suffix-of-one-
        # stream split.
        shuffled = pairs[:]
        random.Random(0).shuffle(shuffled)
        split = int((1 - val_split) * len(shuffled))
        train_pairs, val_pairs = shuffled[:split], shuffled[split:]

        all_text = "\n\n".join(itertools.chain.from_iterable(pairs))
        tokenizer = get_or_build_tokenizer(all_text)

        def encode_pairs(pair_list):
            """Tokenizes every (anchor_text, positive_text) pair into (anchor_ids, positive_ids),
            leaving padding to _pad_batch at actual batch-building time rather than here, since
            different pairs have different lengths and padding needs a per-batch block_size cutoff."""
            return [(tokenizer.encode(a), tokenizer.encode(p)) for a, p in pair_list]

        train_pairs_ids = encode_pairs(train_pairs)
        val_pairs_ids = encode_pairs(val_pairs)

        arch_kwargs = dict(ENCODER_PRESETS[tier])
        arch_kwargs["vocab_size"] = tokenizer.vocab_size  # the real corpus vocab, not the preset's placeholder
        ecfg = EncoderConfig(**arch_kwargs)
        model = Encoder(ecfg)

        cfg = EmbedTrainConfig(block_size=ecfg.block_size, max_steps=max_steps, device=pick_device(device))
        train_embed(model, train_pairs_ids, val_pairs_ids, cfg, run_id=run_id, should_stop=should_stop)
        final_status = "stopped" if (should_stop and should_stop()) else "completed"

        sanity_n = min(20, len(val_pairs))
        sanity_top1 = sanity_check(model, tokenizer, val_pairs[:sanity_n], cfg.device) if sanity_n else None
        if sanity_n:
            print(
                f"sanity check: correct pairing ranked #1 for {round(sanity_top1 * sanity_n)}/{sanity_n} "
                f"(chance ≈ 1/{sanity_n} = {1 / sanity_n:.2f})"
            )

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            tmp_path = Path(f.name)
        torch.save(model.state_dict(), tmp_path)
        try:
            registry.save_run(
                run_id,
                meta={
                    **meta, "status": final_status, "device": str(cfg.device),
                    "sanity_top1_acc": sanity_top1, "sanity_n": sanity_n,
                },
                arch=vars(ecfg),
                train={
                    "max_steps": max_steps, "lr": cfg.lr, "batch_size": cfg.batch_size,
                    "val_split": val_split, "temperature": cfg.temperature,
                },
                tokenizer_ref={"path": str(_shared_tokenizer_path()), "vocab_size": tokenizer.vocab_size},
                checkpoint_path=tmp_path,
            )
        finally:
            tmp_path.unlink()
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    return run_id
