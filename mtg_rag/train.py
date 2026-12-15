"""Pretraining loop for the GPT model in models/gpt.py: next-token prediction over the
project's own rules + card corpus. No hosted LLM, no labeled examples needed - this is
self-supervised language modeling, the same objective (and much of the same code) that
scales up to GPT-2/3/4-style systems; the differences at scale are almost entirely more data,
a bigger model, and more GPUs, not a different algorithm.

This file is the project's second deliberately over-commented module (see models/gpt.py for
the first) - every PyTorch/CUDA mechanic below (device placement, mixed precision via
autocast + GradScaler, gradient accumulation, gradient clipping, the manual LR schedule, the
decay/no-decay optimizer parameter split, pinned-memory transfers) is explained where it's
used, not just named. This machine has no CUDA device (torch.cuda.is_available() is False
here), so every CUDA-specific branch below is written and documented but has only actually
been exercised on the CPU fallback path - worth knowing if something behaves unexpectedly the
first time it runs on a real GPU.

SFT (supervised fine-tuning on labeled game_state/deck_building examples, with the
ignore_index=-100 prompt-masking GPT.forward() already supports) needs a labeled dataset that
doesn't exist yet - see PLAN.md. This module only does pretraining.

    python -m mtg_rag train --tier nano --steps 200 --source both
"""
import itertools
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from elasticsearch import helpers

from . import cardnames, registry
from .config import CARDS_INDEX, RULES_INDEX, RUNS_DIR, SCRATCH_CHECKPOINT_EVERY, SCRATCH_KEEP_LAST
from .es import client
from .models.gpt import GPT, GPTConfig, PreNormResidual
from .tokenizer import CharTokenizer

# ---------- corpus: pulling raw text out of Elasticsearch ----------
#
# Retriever.search_rules/search_cards (retrieve.py) rank a *small* set of documents against one
# query. A pretraining corpus wants the opposite: every document in the index, unranked,
# unfiltered, concatenated into one long text. helpers.scan is Elasticsearch's cursor-based
# "give me literally everything" API - unlike a normal search, it has no practical result-size
# limit, paging through the whole index under the hood.


def iter_rule_texts(es):
    """Yields 'Title. Rule text' for every rule/glossary entry in the rules index."""
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=RULES_INDEX, query=query, source=["title", "text"]):
        src = hit["_source"]
        text = src.get("text", "")
        if text:
            yield f"{src.get('title', '')}. {text}".strip()


def iter_card_texts(es):
    """Yields 'Name. Type line. Oracle text. Rulings...' per card, with the card's own name
    masked out of its own body text via cardnames.anonymize_self_references. Without that
    masking, the easiest way to drive the loss down on a line like 'Sol Ring. Artifact. {T}:
    Add {C}{C}.' would partly be memorizing which name precedes which ability text, rather than
    learning anything that generalizes - the same shortcut-learning concern cardnames.py's
    docstring raises for the (separate, not-yet-built) contrastive embedding model."""
    fields = ["name", "type_line", "oracle_text", "rulings"]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        src = hit["_source"]
        name = src.get("name", "")
        body = " ".join([src.get("type_line", ""), src.get("oracle_text", ""), *src.get("rulings", [])])
        if name and body.strip():
            yield f"{name}. {cardnames.anonymize_self_references(name, body)}"


def build_corpus(source="both", es=None, sample_size=None):
    """source: 'mtg-rules' | 'mtg-cards' | 'both' - the same three choices the frontend's
    Training tab offers for sourceIndex, kept as plain strings (not an enum) so this function
    and that dropdown can't drift out of sync on spelling.

    sample_size caps how many documents feed the corpus (frontend's "Sample size" field).
    itertools.chain keeps both source generators lazy, and islice cuts them off as soon as
    sample_size documents have been yielded - for a small sample_size this stops helpers.scan
    early instead of paging through an entire 30k-card index just to throw most of it away."""
    es = es or client()
    gens = []
    if source in ("mtg-rules", "both"):
        gens.append(iter_rule_texts(es))
    if source in ("mtg-cards", "both"):
        gens.append(iter_card_texts(es))
    texts = itertools.chain(*gens)
    if sample_size is not None:
        texts = itertools.islice(texts, sample_size)
    return "\n\n".join(texts)


def _shared_tokenizer_path():
    """Where the one tokenizer shared by every run lives - see get_or_build_tokenizer's
    docstring just below for why it's shared rather than per-run."""
    return RUNS_DIR / "tokenizer.json"


def get_or_build_tokenizer(text):
    """Tokenizers are shared across runs (registry.py's docstring: each run's tokenizer.json is
    a *pointer* to this, not its own copy) rather than rebuilt per run, so that a checkpoint
    from one pretraining run stays loadable alongside a checkpoint from a later run on the same
    corpus - rebuilding fresh every time would risk assigning the same character a different id
    between runs. If the corpus has since grown a character the saved tokenizer never saw
    (e.g. a new Unicode symbol from newly-ingested cards), it's rebuilt instead of guessing."""
    path = _shared_tokenizer_path()
    if path.exists():
        existing = CharTokenizer.load(path)
        if set(text) <= set(existing.chars):
            return existing
    tok = CharTokenizer.from_text(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(path)
    return tok


# ---------- device & precision ----------


def pick_device(preference="auto"):
    """preference: 'auto' | 'cpu' | 'cuda' (the CLI's --device / the frontend's device choice).
    'auto' is the common case: use a GPU if this machine actually has one visible to torch,
    otherwise fall back to CPU - torch.device itself never does this detection for you, which
    is why every entry point into training resolves a preference string through this function
    rather than constructing a torch.device directly."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def pick_dtype(device):
    """Autocast (used below in both train() and evaluate()) runs chosen ops in a lower-
    precision dtype for speed/memory while keeping numerically sensitive ops in float32
    internally. On CUDA there are two real choices: float16 (half the bits of float32's
    exponent *and* mantissa - narrow dynamic range, so small gradients can underflow to exactly
    zero, which is what GradScaler below exists to prevent) and bfloat16 (float32's exponent
    range, truncated mantissa - never underflows the same way, so it needs no scaler, at the
    cost of needing a GPU new enough to run it at full speed). CPU autocast only supports
    bfloat16 at all. This project defaults to bfloat16 whenever it's usable, for the
    no-scaler-needed simplicity; GradScaler is still implemented in train() below and takes
    over automatically if you pass dtype=torch.float16 explicitly on a CUDA device.
    """
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16
    return torch.bfloat16


# ---------- batching ----------


def get_batch(data, block_size, batch_size, device):
    """data: a 1D LongTensor of token ids for one split (train or val), already resident wherever
    it was created (CPU, built once up front - see run_pretrain below).

    Randomly crops `batch_size` independent windows of length `block_size` out of `data`,
    returning (x, y) where y is x shifted one position to the right: the actual next-token
    targets. This is where "a batch" comes from in language-model training - there's no
    pre-chopped list of examples to shuffle through an epoch at a time the way an image
    classifier would have; every single training step instead samples a fresh set of random
    crops from one long token stream, so the notion of "one epoch" barely applies here.
    """
    # torch.randint's high bound leaves room for both the block_size window and the one extra
    # token (at i + block_size) that becomes the last position's target.
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    # A Python list comprehension of batch_size separate (block_size,) slices, then torch.stack
    # joins them along a new leading dimension - this *is* the batch dimension being created,
    # turning "batch_size separate 1D tensors" into one (batch_size, block_size) 2D tensor.
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    if device.type == "cuda":
        # .pin_memory() copies the tensor into page-locked host RAM, which the GPU's DMA engine
        # can read directly without the OS being able to page it out mid-transfer; combined with
        # non_blocking=True on .to(device), the host->device copy is issued asynchronously and
        # this call returns immediately, letting the CPU start building the *next* batch while
        # this one is still in flight over PCIe instead of blocking on the transfer. Neither
        # call does anything useful without a real CUDA device, which is why it's gated here.
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y


# ---------- optimizer & schedule ----------


def configure_optimizer(model, weight_decay, lr, betas=(0.9, 0.95)):
    """AdamW with the standard GPT-training parameter split: weight decay nudges every weight
    toward zero each step as an L2-ish regularizer, which is the right pressure for the big 2D
    weight matrices (nn.Linear/nn.Embedding) doing the actual computation - but applying the
    same shrink-toward-zero pressure to 1D parameters (LayerNorm's weight/bias, and any bias
    terms, all of which are 1D tensors) would fight their actual job, which is representing a
    learned scale and shift, not a quantity that should trend toward zero.
    """
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:  # true for every parameter here, but the standard guard to keep
            continue  # if a frozen/non-trainable parameter is ever introduced later
        (decay if p.dim() >= 2 else no_decay).append(p)
    param_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # The "fused" AdamW variant runs the whole parameter-update arithmetic as one CUDA kernel
    # instead of one Python-dispatched kernel launch per parameter tensor - a pure GPU-side
    # speed optimization (fewer kernel-launch overheads) with no effect on CPU and no effect on
    # the actual math, so it's only requested when the model's parameters are actually on CUDA.
    fused_ok = "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    use_fused = fused_ok and next(model.parameters()).device.type == "cuda"
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas, fused=use_fused)


def lr_at_step(step, *, max_lr, warmup_steps, max_steps, min_lr_ratio=0.1):
    """Linear warmup, then cosine decay down to min_lr_ratio * max_lr - computed by hand here
    rather than via torch.optim.lr_scheduler, so the actual shape of the schedule is visible as
    plain arithmetic rather than hidden behind a scheduler object's .step() call. (In practice
    torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=...) would wrap exactly this function for
    the same effect, once the formula is trusted enough to stop wanting to see it spelled out -
    that's the "show the mechanism once before reaching for the convenience API" CLAUDE.md asks
    for.) Warmup exists because Adam's moment estimates are still noisy in the very first steps;
    starting at full lr risks a large, badly-aimed step before those estimates stabilize.
    """
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return max_lr * min_lr_ratio
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # eases from 1 down to 0 over the window
    floor = max_lr * min_lr_ratio
    return floor + coeff * (max_lr - floor)


# ---------- eval ----------


@torch.no_grad()
def evaluate(model, data, cfg, eval_iters=20):
    """model.eval() flips off Dropout for the duration (every nn.Module has a .training flag;
    Dropout and BatchNorm are the layers whose forward() actually branches on it - see the note
    on this in models/gpt.py's CausalSelfAttention). We want to measure the model's real,
    un-regularized behavior here, not its training-time behavior. @torch.no_grad() skips
    building the autograd graph entirely for everything in this function, since nothing here
    ever calls .backward() - without it, every one of these eval_iters forward passes would
    uselessly hold onto the activations backward() would need, for no benefit.
    """
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = get_batch(data, cfg.block_size, cfg.batch_size, cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
            _, loss = model(x, y)
        losses[i] = loss.item()  # .item() pulls a single-element tensor out as a plain Python float
    model.train()  # flip back before returning control to the training loop
    return losses.mean().item()


@torch.no_grad()
def generate_sample(model, train_data, tokenizer, cfg, prompt_len=20, max_new_tokens=100):
    """Seeds generation with the first prompt_len tokens of the *training* data (guaranteed to
    be real, in-vocab characters - an arbitrary literal string risks containing a character the
    tokenizer never saw) and decodes max_new_tokens of continuation. Same eval()/train() bracket
    as evaluate() for the same reason: this is meant to show what the model has learned, not its
    training-time (dropout-affected) behavior - though with this project's default dropout=0.0
    the two are currently identical either way.

    At a char-level tokenizer, expect this to look like noise for the first several checkpoints
    and only start resembling real words/structure after enough steps - that's the point of
    showing it over time rather than just once at the end.
    """
    model.eval()
    seed = train_data[:prompt_len].unsqueeze(0).to(cfg.device)  # (1, prompt_len)
    with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
        out = model.generate(seed, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20)
    model.train()
    return tokenizer.decode(out[0].tolist())


@torch.no_grad()
def capture_layer_stats(model, val_data, cfg, eval_iters=None):
    """Mean absolute activation per top-level layer (model.transformer.h), averaged over
    eval_iters val batches - the same aggregation treatment evaluate() gives val_loss. Hooks are
    registered right before this call and removed right after (try/finally), rather than left
    permanently attached behind a boolean flag - that gives zero steady-state hook overhead on
    the hot per-step training path by construction, since the hook objects simply don't exist
    outside this function's call, which only ever runs at eval_interval cadence.

    Hooks the *sublayer* inside each PreNormResidual (the wrapped attention/mlp/etc. module
    itself), not the wrapper - that captures "how much did this layer add," which stays
    meaningful at any depth, rather than the post-residual stream (which tends to grow roughly
    monotonically with depth from pure residual accumulation regardless of any one layer's own
    contribution). A bare StandaloneNorm ("norm" layer kind) has no sublayer to hook, so its own
    norm module is hooked directly - its output is that layer's entire contribution, there being
    no residual to subtract out.

    Returned in model.transformer.h's list order, matching the frontend's cfg.layers order
    position-for-position - the only thing that correlates a frontend diagram node (keyed by a
    frontend-only id the backend has no concept of) to a backend layer is list position, so this
    order must never be reshuffled or re-keyed by kind anywhere in the pipeline.
    """
    eval_iters = eval_iters or cfg.eval_iters
    sums = [0.0] * len(model.transformer.h)
    handles = []

    def make_hook(i):
        def hook(_module, _input, output):
            sums[i] += output.detach().abs().mean().item()
        return hook

    for i, layer in enumerate(model.transformer.h):
        target = layer.sublayer if isinstance(layer, PreNormResidual) else layer.norm
        handles.append(target.register_forward_hook(make_hook(i)))

    model.eval()
    try:
        for _ in range(eval_iters):
            x, _y = get_batch(val_data, cfg.block_size, cfg.batch_size, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                model(x)
    finally:
        model.train()
        for handle in handles:
            handle.remove()

    return [s / eval_iters for s in sums]


# ---------- pause/resume snapshots ----------
#
# A resumable snapshot is a strictly bigger save than the final checkpoint.pt: it needs the
# optimizer's own state (Adam's per-parameter moment estimates - resuming without them would
# restart those estimates from zero, a real discontinuity in the effective step size right
# after resuming) and the RNG state (so get_batch's random crops continue a single unbroken
# random sequence rather than silently reseeding). registry.py only hands back paths - the
# actual torch.save/torch.load of this blob happens here, same boundary run_pretrain's own
# checkpoint.pt save already respects.


def save_resume_checkpoint(run_id, step, model, opt, scaler, keep_last):
    d = registry.resume_step_dir(run_id, step)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        d / "snapshot.pt",
    )
    registry.prune_resume_checkpoints(run_id, keep_last)


def load_resume_checkpoint(run_id, step):
    return torch.load(registry.resume_step_dir(run_id, step) / "snapshot.pt", map_location="cpu")


# ---------- the training loop ----------


@dataclass
class TrainConfig:
    """Every knob train() below reads, bundled into one object so run_pretrain can build it
    once and pass it down, and so a run's hyperparameters are a single plain-data object
    registry.py can serialize as-is into a run's train.json. device/dtype are resolved
    automatically in __post_init__ when left at their defaults - pick_device/pick_dtype's
    own docstrings own that resolution logic, not this class."""

    batch_size: int = 32
    block_size: int = 256
    max_steps: int = 200
    grad_accum_steps: int = 1  # >1 simulates a larger batch than fits in memory at once
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_iters: int = 20
    device: torch.device = field(default_factory=lambda: pick_device("auto"))
    dtype: torch.dtype = None  # resolved in __post_init__ if left as None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = pick_dtype(self.device)


def train(
    model, train_data, val_data, cfg, run_id=None, log_every=10, should_stop=None, tokenizer=None,
    *, should_pause=None, checkpoint_every=None, keep_last_checkpoints=None, start_step=0,
    opt=None, scaler=None,
):
    """run_id, if given, is a registry.py run id: step/loss metrics get appended to it live via
    registry.append_metric as training progresses (so a UI could tail the run's metrics.jsonl
    mid-training), independent of the final checkpoint save that happens after this returns.
    Pass run_id=None to train without touching the filesystem at all - what the unit tests do.

    should_stop, if given, is a zero-arg callable polled once per step (e.g. threading.Event.is_set,
    when training runs on a background thread per request - see train_service.py); returning True
    ends the loop early at a clean step boundary rather than mid-backward-pass. This is cooperative
    cancellation, not a thread kill - the loop has to actually check in for it to take effect.
    should_pause works the same way, checked at the same step boundary, but additionally writes a
    full resumable snapshot (model/optimizer/scaler/RNG state) before breaking - see
    save_resume_checkpoint. The caller (run_pretrain) tells the two apart afterward by re-checking
    whichever callable is still true, the same pattern it already uses for should_stop alone.

    checkpoint_every/keep_last_checkpoints default to config.SCRATCH_CHECKPOINT_EVERY/
    SCRATCH_KEEP_LAST when omitted - every run gets periodic resumable snapshots unless a caller
    opts out with checkpoint_every=0.

    start_step/opt/scaler are resume_pretrain's hook into an otherwise-identical loop: a resumed
    run passes the step to continue from and the already-reloaded optimizer/scaler (with their
    state restored) instead of letting this function build fresh ones, so training picks up
    exactly where it left off rather than restarting Adam's moment estimates and the loss-scale
    factor from scratch.

    tokenizer, if given (and run_id is also given), generates and logs a short text sample at the
    same eval_interval cadence as the val-loss check below - see generate_sample's docstring.
    """
    checkpoint_every = SCRATCH_CHECKPOINT_EVERY if checkpoint_every is None else checkpoint_every
    keep_last_checkpoints = SCRATCH_KEEP_LAST if keep_last_checkpoints is None else keep_last_checkpoints

    model.to(cfg.device)
    if opt is None:
        opt = configure_optimizer(model, cfg.weight_decay, cfg.lr)
    if scaler is None:
        # GradScaler multiplies the loss up by a large factor before backward() so that gradients
        # which would otherwise underflow to exactly zero in float16's narrow exponent range don't,
        # then unscales them back down before the optimizer actually applies them; it also watches
        # for inf/nan in the gradients (a sign the current scale factor is too aggressive for this
        # step) and *skips* that optimizer step while shrinking the scale for next time, rather than
        # applying a corrupted update to the weights. enabled=False (the bfloat16/CPU case here)
        # makes every method below a documented no-op that passes its argument straight through -
        # which is exactly why the loop can call scaler.scale/unscale_/step/update unconditionally
        # regardless of dtype, with no separate code path needed for the "no scaler" case.
        scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))

    model.train()
    t0 = time.time()
    for step in range(start_step, cfg.max_steps):
        if should_stop is not None and should_stop():
            break
        if should_pause is not None and should_pause():
            if run_id:
                save_resume_checkpoint(run_id, step, model, opt, scaler, keep_last_checkpoints)
            break
        lr = lr_at_step(
            step, max_lr=cfg.lr, warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps, min_lr_ratio=cfg.min_lr_ratio,
        )
        for group in opt.param_groups:
            group["lr"] = lr  # no scheduler object - each group's lr is overwritten in place

        # set_to_none=True makes zero_grad() drop each parameter's old .grad tensor entirely
        # (a fresh one gets allocated by the next backward()) rather than overwriting it with
        # zeros in place - one fewer full-tensor write per parameter, per step, than the
        # historical default of set_to_none=False.
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            x, y = get_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                _, loss = model(x, y)
                # backward() always *adds* onto whatever's already sitting in each parameter's
                # .grad (that accumulation is literally the mechanism grad_accum_steps exploits,
                # and exactly why zero_grad() above only runs once per outer step, not once per
                # micro-step) - so dividing the loss by grad_accum_steps here, before backward(),
                # is what makes N accumulated micro-batch gradients sum to the same thing one
                # single backward() over a batch N times as large would have produced. Skip this
                # division and the effective gradient (and therefore the effective lr) would
                # silently be grad_accum_steps times too large.
                loss = loss / cfg.grad_accum_steps
            # scaler.scale(x) multiplies by the current scale factor (identity when disabled);
            # .backward() populates every parameter's .grad via autograd as usual either way.
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        # Gradients are still in "scaled" units at this point; unscale_ divides them back down
        # in place before clipping, since the clip threshold is meant to apply to the true
        # gradient magnitude, not an arbitrarily inflated one.
        scaler.unscale_(opt)
        # clip_grad_norm_ computes one combined L2 norm across *every* parameter's gradient
        # (treating the whole model as one long flattened vector of gradients) and, only if that
        # norm exceeds grad_clip, rescales every gradient proportionally so the combined norm
        # becomes exactly grad_clip. A cheap guard against the occasional unlucky batch producing
        # an outsized gradient that would otherwise take an overly large, destabilizing step. The
        # returned value is the *pre-clip* norm - logging it is what lets a chart show clipping
        # actually kicking in (points where grad_norm > cfg.grad_clip).
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)  # calls opt.step() unless this round's gradients were inf/nan
        scaler.update()  # adjusts the scale factor up/down for next iteration

        if run_id and step % log_every == 0:
            registry.append_metric(
                run_id,
                {
                    "step": step, "loss": accum_loss, "lr": lr, "elapsed_s": time.time() - t0,
                    "grad_norm": grad_norm.item(),
                },
            )

        is_last = step == cfg.max_steps - 1
        if (step + 1) % cfg.eval_interval == 0 or is_last:
            val_loss = evaluate(model, val_data, cfg, eval_iters=cfg.eval_iters)
            if run_id:
                registry.append_metric(run_id, {"step": step, "val_loss": val_loss})
            if run_id and tokenizer is not None:
                sample = generate_sample(model, train_data, tokenizer, cfg)
                registry.append_metric(run_id, {"step": step, "sample": sample})
            if run_id:
                layer_stats = capture_layer_stats(model, val_data, cfg)
                registry.append_metric(run_id, {"step": step, "layer_stats": layer_stats})

        # A snapshot saved here stores step+1, not step: this step has *just* finished, so the
        # next step to resume from is one past it - the opposite convention from the should_pause
        # branch above, which saves `step` directly since that step hasn't run yet. Both branches
        # agree on what the stored number actually means: "the next step resume_pretrain should
        # execute."
        if run_id and checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_resume_checkpoint(run_id, step + 1, model, opt, scaler, keep_last_checkpoints)

    return model


# ---------- orchestration: corpus -> tokens -> model -> registry ----------


def run_pretrain(
    layers, n_embd, block_size, source="both", max_steps=200, device="auto", purpose=None,
    sample_size=None, val_split=0.1, run_id=None, should_stop=None, should_pause=None, tier=None,
    lr=None, warmup_steps=None, weight_decay=None, grad_clip=None,
    checkpoint_every=None, keep_last_checkpoints=None,
):
    """End to end: pull the corpus from Elasticsearch, tokenize it, build a model from the given
    architecture, train it, and save a run to the registry. Returns the run_id.

    layers/n_embd/block_size are the full architecture payload - a plain list[dict] of layer
    specs plus the two global shape fields (see models/gpt.py's GPTConfig docstring for the
    per-kind spec shape). This takes the exact same shape whether it came from one of
    models/sizing.py's PRESETS (expanded by the caller - see cli.py's cmd_train) or a fully
    custom stack built in the frontend's Build Model tab: there is no separate "preset" code
    path, every architecture trains through this one. `tier` is purely a display label written
    into meta.json when the caller happens to know one (e.g. "nano") - never a structural lookup.

    run_id can be supplied by the caller (train_service.py does this) so a status endpoint can
    find the run's directory - with its "running" meta.json and growing metrics.jsonl - before
    this function ever returns; otherwise one is minted here and the run is only visible once
    finished. The initial registry.save_run below happens before the (potentially slow) corpus
    pull and training loop specifically so that early visibility holds true.

    arch/train/tokenizer_ref are written to the registry a second time right after the model is
    built - not just at the very end as before - so a run paused partway through already has
    everything resume_pretrain needs on disk; train_json also now records sample_size/source,
    which the original end-of-run write never did, since resuming needs them to rebuild an
    equivalent corpus split (re-pulling from ES isn't guaranteed byte-identical if the index
    changed in between - accepted, not solved with a corpus snapshot cache, for a local
    single-user dev tool).

    should_pause works like should_stop (see train()'s docstring) but lands the run in a new
    "paused" status that skips the final checkpoint.pt write entirely - the periodic/pause-time
    resume snapshot is authoritative until resume_pretrain finishes the job and this function's
    normal "completed" path runs for real.

    lr/warmup_steps/weight_decay/grad_clip: optional overrides for TrainConfig's own defaults
    (3e-4, 20, 0.1, 1.0) - None (the default here) means "use whatever TrainConfig already
    defaults to," not "pass None through to TrainConfig" (which would be a dataclass type error).
    """
    run_id = run_id or registry.new_run_id("gen-pretrain")
    meta = {
        "kind": "gen-pretrain", "purpose": purpose, "status": "running",
        "tier": tier, "source": source, "device": device,
    }
    registry.save_run(run_id, meta=meta)

    try:
        text = build_corpus(source=source, sample_size=sample_size)
        if len(text) < 1000:
            raise RuntimeError(
                f"corpus from source={source!r} is only {len(text)} chars - is Elasticsearch "
                "ingested? See README's ingest commands."
            )

        tokenizer = get_or_build_tokenizer(text)
        ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split = int((1 - val_split) * len(ids))
        train_ids, val_ids = ids[:split], ids[split:]

        # The real corpus vocab, not a preset placeholder - GPTConfig.layers/n_embd/block_size
        # are exactly what the caller passed in, untouched.
        gcfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=block_size, layers=layers, n_embd=n_embd)
        model = GPT(gcfg)

        overrides = {
            "lr": lr, "warmup_steps": warmup_steps, "weight_decay": weight_decay, "grad_clip": grad_clip,
        }
        cfg = TrainConfig(
            block_size=gcfg.block_size, max_steps=max_steps, device=pick_device(device),
            **{k: v for k, v in overrides.items() if v is not None},
        )
        train_json = {
            "max_steps": max_steps, "lr": cfg.lr, "batch_size": cfg.batch_size, "val_split": val_split,
            "warmup_steps": cfg.warmup_steps, "weight_decay": cfg.weight_decay, "grad_clip": cfg.grad_clip,
            "grad_accum_steps": cfg.grad_accum_steps, "sample_size": sample_size, "source": source,
        }
        tokenizer_ref = {"path": str(_shared_tokenizer_path()), "vocab_size": tokenizer.vocab_size}
        registry.save_run(run_id, meta=meta, arch=vars(gcfg), train=train_json, tokenizer_ref=tokenizer_ref)

        train(
            model, train_ids, val_ids, cfg, run_id=run_id, should_stop=should_stop,
            should_pause=should_pause, tokenizer=tokenizer,
            checkpoint_every=checkpoint_every, keep_last_checkpoints=keep_last_checkpoints,
        )
        if should_pause and should_pause():
            final_status = "paused"
        elif should_stop and should_stop():
            final_status = "stopped"
        else:
            final_status = "completed"

        if final_status == "paused":
            registry.save_run(run_id, meta={**meta, "status": "paused", "device": str(cfg.device)})
        else:
            # torch.save pickles the model's state_dict (an OrderedDict of {parameter_name: tensor}) -
            # weights only, not the Python class/code, which is why loading it back later needs a
            # GPTConfig matching this run's arch.json to first construct an identical GPT, then
            # model.load_state_dict(torch.load(...)) to pour these tensors into it.
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
                tmp_path = Path(f.name)
            torch.save(model.state_dict(), tmp_path)
            try:
                registry.save_run(
                    run_id,
                    meta={**meta, "status": final_status, "device": str(cfg.device)},
                    arch=vars(gcfg), train=train_json, tokenizer_ref=tokenizer_ref,
                    checkpoint_path=tmp_path,
                )
            finally:
                tmp_path.unlink()
            # Neither a completed nor a stopped run is ever resumed from again (only a "running"
            # run can be paused in the first place) - free the now-unneeded resume snapshots.
            registry.prune_resume_checkpoints(run_id, keep_last=0)
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    return run_id


def resume_pretrain(run_id, max_steps=None, device=None, should_stop=None, should_pause=None, checkpoint_every=None, keep_last_checkpoints=None):
    """Continues a "paused" run from its latest resume snapshot, in the same run directory (so
    metrics.jsonl keeps appending rather than restarting). Rebuilds the corpus from ES using the
    exact source/sample_size recorded in train.json by run_pretrain above - see that function's
    docstring for why this isn't guaranteed byte-identical to the original pull, an accepted gap.
    max_steps/device, if given, override the run's originally recorded values (e.g. to extend a
    run past what it was first started with); should_stop/should_pause/checkpoint_every/
    keep_last_checkpoints are passed straight through to train(), same as run_pretrain."""
    run = registry.load_run(run_id)
    if run is None:
        raise ValueError(f"no run found: {run_id!r}")
    meta = run["meta"]
    if meta.get("status") != "paused":
        raise ValueError(f"run {run_id!r} has status {meta.get('status')!r}, not 'paused'")
    if run["arch"] is None or run["train"] is None or run["tokenizer"] is None:
        raise ValueError(f"run {run_id!r} is missing arch.json/train.json/tokenizer.json needed to resume")

    resume_step = registry.latest_resume_step(run_id)
    if resume_step is None:
        raise ValueError(f"run {run_id!r} has no resume snapshot to continue from")
    snapshot = load_resume_checkpoint(run_id, resume_step)

    train_cfg_saved = run["train"]
    tokenizer = CharTokenizer.load(Path(run["tokenizer"]["path"]))
    gcfg = GPTConfig(**run["arch"])
    model = GPT(gcfg)
    model.load_state_dict(snapshot["model_state_dict"])

    cfg = TrainConfig(
        block_size=gcfg.block_size,
        max_steps=max_steps if max_steps is not None else train_cfg_saved["max_steps"],
        device=pick_device(device or meta.get("device", "auto")),
        batch_size=train_cfg_saved["batch_size"], lr=train_cfg_saved["lr"],
        warmup_steps=train_cfg_saved["warmup_steps"], weight_decay=train_cfg_saved["weight_decay"],
        grad_clip=train_cfg_saved["grad_clip"], grad_accum_steps=train_cfg_saved.get("grad_accum_steps", 1),
    )
    model.to(cfg.device)

    opt = configure_optimizer(model, cfg.weight_decay, cfg.lr)
    opt.load_state_dict(snapshot["optimizer_state_dict"])
    scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))
    scaler.load_state_dict(snapshot["scaler_state_dict"])
    torch.set_rng_state(snapshot["rng_state"])
    if snapshot.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(snapshot["cuda_rng_state"])

    meta = {**meta, "status": "running"}
    registry.save_run(run_id, meta=meta)

    try:
        text = build_corpus(source=train_cfg_saved.get("source", "both"), sample_size=train_cfg_saved.get("sample_size"))
        ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        split = int((1 - train_cfg_saved["val_split"]) * len(ids))
        train_ids, val_ids = ids[:split], ids[split:]

        train(
            model, train_ids, val_ids, cfg, run_id=run_id, should_stop=should_stop,
            should_pause=should_pause, tokenizer=tokenizer, start_step=resume_step,
            opt=opt, scaler=scaler, checkpoint_every=checkpoint_every, keep_last_checkpoints=keep_last_checkpoints,
        )
        if should_pause and should_pause():
            final_status = "paused"
        elif should_stop and should_stop():
            final_status = "stopped"
        else:
            final_status = "completed"

        if final_status == "paused":
            registry.save_run(run_id, meta={**meta, "status": "paused"})
        else:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
                tmp_path = Path(f.name)
            torch.save(model.state_dict(), tmp_path)
            try:
                registry.save_run(run_id, meta={**meta, "status": final_status}, checkpoint_path=tmp_path)
            finally:
                tmp_path.unlink()
            registry.prune_resume_checkpoints(run_id, keep_last=0)
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    return run_id
