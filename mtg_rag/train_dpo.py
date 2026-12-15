"""DPO (Direct Preference Optimization) post-training alignment for an already-pretrained GPT
checkpoint from train.py.

Where this differs from train.py (next-token pretraining) and train_embed.py (contrastive
embedding pretraining): both of those learn from scratch, self-supervised, on raw corpus text.
DPO instead starts from an EXISTING trained policy (a completed gen-pretrain run's checkpoint)
and nudges it using (prompt, chosen, rejected) PREFERENCE triples - no separate reward model,
no on-policy sampling/PPO, just a supervised loss computed from log-probabilities the model
already produces on a normal forward pass (Rafailov et al. 2023, "Direct Preference
Optimization: Your Language Model is Secretly a Reward Model").

Preference data honesty note: this project has no human preference labels (no RLHF-style
"which response do you prefer" annotations exist, and collecting them is out of scope). The
preference signal built below is instead a cheap, VERIFIABLE one: for "Explain {rule title}."
the real rule text is `chosen`, a different (real but mismatched) rule's text is `rejected`;
same idea for cards. This teaches "prefer the response that's actually about the right
subject" - a real, non-fabricated preference, just a narrow one. It does NOT teach style,
helpfulness, or safety preferences the way human-labeled DPO data would; that's an honest
limitation, not a shortcut being hidden.

    python -m mtg_rag align --parent-run gen-pretrain-20261213-061813-557228 --steps 200
"""
import copy
import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from elasticsearch import helpers
from torch.nn import functional as F

from . import registry
from .config import CARDS_INDEX, RULES_INDEX
from .es import client
from .models.gpt import GPT, GPTConfig
from .tokenizer import CharTokenizer
from .train import configure_optimizer, lr_at_step, pick_device, pick_dtype

# ---------- preference pairs: real-but-mismatched text as the "rejected" side ----------
#
# See this module's docstring for why this is an honest, if narrow, preference signal rather
# than a human judgment. Each example is (prompt, chosen_text, rejected_text); chosen is the
# true answer for the prompt's subject, rejected is some OTHER entry's true text for a
# different subject, wearing this prompt's template.


def _iter_rule_entries(es):
    """Yields (title, text) for every rule/glossary entry - unlike train.py's iter_rule_texts,
    kept as a (subject, body) pair rather than one joined string, since DPO needs the prompt
    and response held apart (the prompt becomes "Explain {title}.", not part of the response)."""
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=RULES_INDEX, query=query, source=["title", "text"]):
        src = hit["_source"]
        title, text = src.get("title", "").strip(), src.get("text", "").strip()
        if title and text:
            yield title, text


def _iter_card_entries(es):
    """Yields (name, body) per card - body is type_line + oracle_text + rulings joined, with
    no self-reference masking (unlike train.py/train_embed.py's card text): here a rejected
    response naturally mentioning a *different* card's name is a feature, not a shortcut to
    guard against - it's additional, honest evidence that the rejected text is off-topic."""
    fields = ["name", "type_line", "oracle_text", "rulings"]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        src = hit["_source"]
        name = src.get("name", "").strip()
        body = " ".join([src.get("type_line", ""), src.get("oracle_text", ""), *src.get("rulings", [])]).strip()
        if name and body:
            yield name, body


def _pair_with_mismatches(raw, seed=0):
    """raw: list[(prompt, chosen_text)]. Returns list[(prompt, chosen, rejected)] where rejected
    is always some OTHER entry's chosen_text, never a copy of the same row's own - a cheap
    stand-in for "a response some other, unrelated query would have produced," wearing this
    row's prompt template. Pure (no ES), unlike build_dpo_examples below, which is why it's
    split out: this is the part worth unit-testing directly (same reasoning train_embed.py's
    _card_pair/_rule_pair get tested directly while their ES-scanning callers don't).

    A derangement-ish shuffle: rejected_index(i) is never i itself - repeatedly reshuffling a
    fixed permutation until no position maps to itself, rather than a per-item random "pick
    anything but myself" draw, so the whole assignment is one reproducible seeded operation
    instead of N separate ones.
    """
    if len(raw) < 2:
        return []
    rng = random.Random(seed)
    order = list(range(len(raw)))
    for _ in range(10):  # a handful of reshuffles is overwhelmingly likely to clear every fixed point
        rng.shuffle(order)
        if all(order[i] != i for i in range(len(order))):
            break
    else:
        # Vanishingly unlikely at any real sample size, but deterministically fixed if it ever
        # happens: rotate by one, which can never leave a position mapped to itself.
        order = order[1:] + order[:1]
    return [(raw[i][0], raw[i][1], raw[order[i]][1]) for i in range(len(raw))]


def build_dpo_examples(source="both", es=None, sample_size=None, seed=0):
    """Returns list[(prompt, chosen, rejected)]. Pulls (subject, chosen_text) pairs from
    Elasticsearch via source-appropriate prompt templates, then pairs each with a mismatched
    rejected text - see _pair_with_mismatches for the actual pairing logic."""
    es = es or client()
    raw = []  # (prompt, chosen_text)
    if source in ("mtg-rules", "both"):
        raw.extend((f"Explain {title}.", text) for title, text in _iter_rule_entries(es))
    if source in ("mtg-cards", "both"):
        raw.extend((f"What does {name} do?", body) for name, body in _iter_card_entries(es))
    if sample_size is not None:
        raw = raw[:sample_size]
    return _pair_with_mismatches(raw, seed=seed)


# ---------- tokenize + pad: (prompt, response) -> (ids, labels) with the SFT-style -100 mask ----------


def _encode_example(tokenizer, prompt, response, block_size):
    """ids = prompt tokens followed by response tokens, truncated to block_size; labels mirrors
    ids but with every prompt position replaced by -100 - the same ignore_index convention
    GPT.forward's SFT masking already uses, reused here so sequence_logp (below) only sums
    log-probabilities over the response span, never the prompt the model was merely given."""
    prompt_ids = tokenizer.encode(prompt + " ")
    response_ids = tokenizer.encode(response)
    ids = (prompt_ids + response_ids)[:block_size]
    labels = ([-100] * len(prompt_ids) + response_ids)[:block_size]
    return ids, labels


def _pad_dpo_batch(examples, block_size, device):
    """examples: list of (ids, labels) same-length pairs. Right-pads both to block_size - ids
    with token id 0 (an arbitrary filler, never read as meaningful - see labels), labels with
    -100 (so padding contributes nothing to sequence_logp, exactly like a masked prompt
    position). Right-padding a CAUSAL model's input is "free": causal attention already stops
    every real position from attending to anything after it, padding included, so padding on
    the right can never contaminate a real position's computation the way it could in a
    bidirectional model (contrast models/encoder.py's Encoder, which needs an explicit
    attention_mask for exactly this reason - GPT never does)."""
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


def get_dpo_batch(chosen_encoded, rejected_encoded, block_size, batch_size, device):
    """chosen_encoded/rejected_encoded: parallel lists of (ids, labels), same length, row i of
    each being the chosen/rejected side of the same example (same contract as train_embed.py's
    get_pair_batch: both sides sampled with the SAME random indices, so they stay each other's
    true match)."""
    ix = torch.randint(len(chosen_encoded), (batch_size,)).tolist()
    chosen_batch = _pad_dpo_batch([chosen_encoded[i] for i in ix], block_size, device)
    rejected_batch = _pad_dpo_batch([rejected_encoded[i] for i in ix], block_size, device)
    return chosen_batch, rejected_batch


# ---------- sequence log-probability ----------


def sequence_logp(model, ids, labels):
    """Sum of log p(label_t | context_<=t) over every non-masked (label != -100) position in
    each row - one scalar per batch row, shape (B,).

    This hand-computes what F.cross_entropy's internals already do (log_softmax, then pick out
    the true token's log-probability) but keeps the result PER SEQUENCE instead of collapsing
    straight to one batch-mean scalar loss the way GPT.forward's own built-in loss does - DPO
    needs chosen's and rejected's sequence log-probs held apart so they can be compared against
    each other per example, not averaged together as if they were just more next-token-
    prediction targets.

    ids/labels: (B, T) - see _encode_example/_pad_dpo_batch for how they're built; targets=None
    is passed to model() deliberately so GPT.forward computes no loss of its own, only logits.
    """
    logits, _ = model(ids)  # (B, T, vocab_size)
    log_probs = F.log_softmax(logits, dim=-1)  # true per-token log-probabilities, same dtype as logits
    mask = labels != -100
    # gather's index tensor must contain valid (non-negative, in-range) indices everywhere, even
    # at positions this call doesn't actually care about - labels there is literally -100, not a
    # usable vocabulary index. clamp(min=0) substitutes a harmless dummy index (vocabulary entry
    # 0) at those positions; the gathered value there gets multiplied by `mask` (0) and summed
    # away two lines down regardless of what it is, so the substitution never affects the result.
    safe_labels = labels.clamp(min=0)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # (B, T)
    return (token_logp * mask).sum(dim=-1)  # (B,): summed over only the real response positions


# ---------- the DPO loss ----------


def dpo_loss(policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp, beta=0.1):
    """Direct Preference Optimization's loss, applied to one batch of sequence log-probs.

    Theory: a chosen response should become more likely under the POLICY RELATIVE TO a frozen
    reference model (a copy of the policy frozen at the moment DPO starts - here, the loaded
    gen-pretrain checkpoint), and a rejected response should become less likely, relative to
    that same reference. "Relative to the reference" is the entire point of subtracting
    ref_margin below: without it, the loss could be driven down by uniformly raising every
    response's probability (which doesn't actually express any preference) or by the policy
    drifting arbitrarily far from a sane starting point chasing an ever-larger raw margin.
    `beta` scales how strongly a given margin difference is rewarded/penalized - algebraically,
    it plays the same role a KL-divergence penalty's strength would in the RLHF objective this
    loss is a closed-form solution to (see the DPO paper's derivation), even though no explicit
    KL term appears anywhere in this formula.

    F.logsigmoid(implicit_reward_diff) is the Bradley-Terry pairwise-preference model: the
    larger the (policy's margin beyond what the reference already had), the closer logsigmoid
    gets to 0 (low loss); a negative value (policy prefers rejected MORE than the reference
    did) pushes loss up. Negating and averaging over the batch gives the one scalar
    backward() needs.

    Returns (loss, implicit_reward_diff) - the latter not used in the backward pass itself, but
    logged by train_dpo below as "reward_margin" (positive mean = policy is, on average,
    separating chosen from rejected more than the frozen reference did) and used to compute a
    preference-accuracy metric (what fraction of a batch has positive margin).
    """
    policy_margin = policy_chosen_logp - policy_rejected_logp
    ref_margin = ref_chosen_logp - ref_rejected_logp
    implicit_reward_diff = beta * (policy_margin - ref_margin)
    loss = -F.logsigmoid(implicit_reward_diff).mean()
    return loss, implicit_reward_diff


# ---------- eval ----------


@torch.no_grad()
def evaluate_dpo(policy, ref, chosen_ids, rejected_ids, cfg, eval_iters=20):
    """Mirrors train.py's evaluate() / train_embed.py's evaluate_embed(): model.eval() for the
    duration, @torch.no_grad() since nothing here calls .backward(). Reports both the raw DPO
    loss and preference accuracy (fraction of the batch where the policy's own margin -
    policy_chosen_logp minus policy_rejected_logp, with no reference involved - is positive),
    the more intuitive "is it actually getting this right" companion number."""
    policy.eval()
    losses = torch.zeros(eval_iters)
    accs = torch.zeros(eval_iters)
    for i in range(eval_iters):
        (c_ids, c_labels), (r_ids, r_labels) = get_dpo_batch(chosen_ids, rejected_ids, cfg.block_size, cfg.batch_size, cfg.device)
        with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
            policy_chosen = sequence_logp(policy, c_ids, c_labels)
            policy_rejected = sequence_logp(policy, r_ids, r_labels)
            ref_chosen = sequence_logp(ref, c_ids, c_labels)
            ref_rejected = sequence_logp(ref, r_ids, r_labels)
            loss, _ = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=cfg.beta)
        accs[i] = (policy_chosen > policy_rejected).float().mean().item()
        losses[i] = loss.item()
    policy.train()
    return losses.mean().item(), accs.mean().item()


# ---------- the training loop ----------


@dataclass
class DpoTrainConfig:
    """train.TrainConfig's counterpart for DPO (same device/dtype/optimizer/schedule/grad-accum
    knobs - see that class's docstring), plus beta (the DPO loss's reference-deviation
    strength). block_size and the optimizer's lr default lower than pretraining's (1e-5 vs
    3e-4): DPO is a small nudge to an already-trained policy, not training from scratch - a
    pretraining-sized learning rate here would risk wrecking what the base checkpoint already
    learned before any preference signal gets a chance to take effect."""

    batch_size: int = 16
    block_size: int = 256
    max_steps: int = 200
    grad_accum_steps: int = 1
    lr: float = 1e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_iters: int = 20
    beta: float = 0.1
    device: torch.device = field(default_factory=lambda: pick_device("auto"))
    dtype: torch.dtype = None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = pick_dtype(self.device)


def train_dpo(policy, ref, train_chosen, train_rejected, val_chosen, val_rejected, cfg, run_id=None, log_every=10, should_stop=None):
    """Mirrors train.py's train()/train_embed.py's train_embed() almost line for line (grad
    accumulation, GradScaler, the hand-rolled warmup+cosine LR schedule, grad clipping,
    periodic registry logging, cooperative should_stop cancellation) - the real difference is
    what happens inside the grad_accum inner loop: FOUR forward passes (policy on chosen,
    policy on rejected, ref on chosen, ref on rejected - the ref two under no_grad, since that
    model is frozen and never receives an optimizer step) feeding dpo_loss instead of a model
    computing its own loss internally the way GPT.forward's SFT path does.

    ref is never moved by an optimizer and never has its own GradScaler/backward call - it's
    only ever read from, which is the entire mechanism that keeps it "frozen" (no code path
    ever calls dpo_loss's gradient back into ref's parameters, since ref_chosen/ref_rejected
    are computed inside torch.no_grad() below)."""
    policy.to(cfg.device)
    ref.to(cfg.device)
    ref.eval()
    opt = configure_optimizer(policy, cfg.weight_decay, cfg.lr)
    scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))

    policy.train()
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
        accum_margin = 0.0
        for _ in range(cfg.grad_accum_steps):
            (c_ids, c_labels), (r_ids, r_labels) = get_dpo_batch(
                train_chosen, train_rejected, cfg.block_size, cfg.batch_size, cfg.device
            )
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                policy_chosen = sequence_logp(policy, c_ids, c_labels)
                policy_rejected = sequence_logp(policy, r_ids, r_labels)
                with torch.no_grad():  # ref is frozen - no graph needed, no gradient ever flows into it
                    ref_chosen = sequence_logp(ref, c_ids, c_labels)
                    ref_rejected = sequence_logp(ref, r_ids, r_labels)
                loss, margin = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=cfg.beta)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            accum_loss += loss.item()
            accum_margin += margin.mean().item() / cfg.grad_accum_steps

        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        if run_id and step % log_every == 0:
            registry.append_metric(
                run_id,
                {
                    "step": step, "loss": accum_loss, "lr": lr, "elapsed_s": time.time() - t0,
                    "grad_norm": grad_norm.item(), "reward_margin": accum_margin,
                },
            )

        is_last = step == cfg.max_steps - 1
        if (step + 1) % cfg.eval_interval == 0 or is_last:
            val_loss, val_acc = evaluate_dpo(policy, ref, val_chosen, val_rejected, cfg, eval_iters=cfg.eval_iters)
            if run_id:
                registry.append_metric(run_id, {"step": step, "val_loss": val_loss, "val_acc": val_acc})

    return policy


# ---------- orchestration: parent checkpoint -> preference pairs -> DPO run ----------


def run_dpo(
    parent_run_id, source="both", max_steps=200, device="auto", beta=0.1,
    sample_size=None, val_split=0.1, run_id=None, should_stop=None,
    lr=None, warmup_steps=None, batch_size=None, grad_clip=None,
):
    """End to end: load a completed gen-pretrain run's checkpoint as the starting policy (and a
    frozen copy of it as the reference model), build preference pairs from Elasticsearch,
    DPO-train, and save a new run under kind="gen-dpo" with parent_run_id in its meta - the
    lineage link the frontend's Align tab uses to show "this alignment run started from that
    pretrain run." Mirrors train.py's run_pretrain / train_embed.py's run_embed_pretrain shape:
    mint run_id -> save a "running" meta immediately -> try/except wrapping the whole body so a
    failure still gets recorded as status="error" -> save the final checkpoint.
    """
    parent = registry.load_run(parent_run_id)
    if parent is None:
        raise ValueError(f"no run found: {parent_run_id!r}")
    if parent["meta"].get("status") != "completed":
        raise ValueError(
            f"parent run {parent_run_id!r} has status {parent['meta'].get('status')!r}, not 'completed' - "
            "DPO needs a finished pretraining checkpoint to start from."
        )
    if parent["checkpoint_path"] is None or parent["arch"] is None:
        raise ValueError(f"parent run {parent_run_id!r} is missing its checkpoint or arch.json")
    if parent["tokenizer"] is None:
        raise ValueError(f"parent run {parent_run_id!r} has no recorded tokenizer")

    run_id = run_id or registry.new_run_id("gen-dpo")
    meta = {
        "kind": "gen-dpo", "purpose": parent["meta"].get("purpose"), "status": "running",
        "parent_run_id": parent_run_id, "beta": beta, "source": source, "device": device,
    }
    registry.save_run(run_id, meta=meta)

    try:
        # Loaded by reference, never rebuilt: this tokenizer's id assignment must exactly match
        # what the loaded checkpoint's embedding table was trained against (get_or_build_tokenizer's
        # "rebuild on a new character" behavior, used by train.py/train_embed.py when training
        # from scratch, would silently break that alignment here).
        tokenizer = CharTokenizer.load(Path(parent["tokenizer"]["path"]))

        gcfg = GPTConfig(**parent["arch"])
        policy = GPT(gcfg)
        policy.load_state_dict(torch.load(parent["checkpoint_path"], map_location="cpu"))
        # deepcopy before any training happens: ref is a fully independent set of weights/
        # buffers from this point on, sharing no storage with policy - policy's optimizer steps
        # can never leak into it, and ref's own (frozen) forward passes can never affect policy.
        ref = copy.deepcopy(policy)
        for p in ref.parameters():
            p.requires_grad_(False)

        examples = build_dpo_examples(source=source, sample_size=sample_size)
        if len(examples) < 20:
            raise RuntimeError(
                f"only {len(examples)} preference pairs from source={source!r} - is Elasticsearch "
                "ingested? See README's ingest commands."
            )
        shuffled = examples[:]
        random.Random(0).shuffle(shuffled)
        split = int((1 - val_split) * len(shuffled))
        train_examples, val_examples = shuffled[:split], shuffled[split:]

        def encode(example_list):
            chosen, rejected = [], []
            for prompt, chosen_text, rejected_text in example_list:
                chosen.append(_encode_example(tokenizer, prompt, chosen_text, gcfg.block_size))
                rejected.append(_encode_example(tokenizer, prompt, rejected_text, gcfg.block_size))
            return chosen, rejected

        train_chosen, train_rejected = encode(train_examples)
        val_chosen, val_rejected = encode(val_examples)

        overrides = {"lr": lr, "warmup_steps": warmup_steps, "batch_size": batch_size, "grad_clip": grad_clip}
        cfg = DpoTrainConfig(
            block_size=gcfg.block_size, max_steps=max_steps, beta=beta, device=pick_device(device),
            **{k: v for k, v in overrides.items() if v is not None},
        )
        train_dpo(
            policy, ref, train_chosen, train_rejected, val_chosen, val_rejected,
            cfg, run_id=run_id, should_stop=should_stop,
        )
        final_status = "stopped" if (should_stop and should_stop()) else "completed"

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            tmp_path = Path(f.name)
        torch.save(policy.state_dict(), tmp_path)
        try:
            registry.save_run(
                run_id,
                meta={**meta, "status": final_status, "device": str(cfg.device)},
                arch=parent["arch"],  # DPO changes weights, never the architecture
                train={
                    "max_steps": max_steps, "lr": cfg.lr, "batch_size": cfg.batch_size,
                    "val_split": val_split, "beta": cfg.beta, "warmup_steps": cfg.warmup_steps,
                    "grad_clip": cfg.grad_clip,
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
