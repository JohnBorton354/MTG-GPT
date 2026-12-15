"""LoRA fine-tuning for game_state/deck_building on a public pretrained base - see
lora_base.py and PLAN.md Phase 2.5 / CLAUDE.md for why these two purposes use a frozen public
base plus a trained adapter instead of a from-scratch model. Two training objectives:

1. Domain-adaptive continued pretraining (available immediately): plain next-token prediction
   over the same mtg-rules/mtg-cards corpus train.build_corpus() already pulls, retokenized
   through the base model's own BPE tokenizer. Adapts the base's general reasoning to this
   project's vocabulary (including the new MTG symbol tokens) with zero new data collection.
2. Instruction-tuned SFT (once a datagen/*.py script has produced a purpose's JSONL dataset):
   (prompt, completion) pairs rendered through the tokenizer's chat template, loss masked to
   the completion only via the same ignore_index=-100 convention train_sft.py already uses.

Only the base model's new MTG-symbol embedding rows and the LoRA adapter matrices ever train;
every pretrained base weight stays frozen. peft's LoraConfig(modules_to_save=[...]) handles
bundling a trainable embedding/lm_head copy into the adapter (needed for Compare's clean
set_adapter() hot-swap - see lora_compare.py), but that alone makes the *whole* embedding
matrix nominally trainable, not just the new rows - _freeze_old_embedding_rows's backward hook
is what actually restricts training to them.

Key gotcha vs. this project's own train.get_batch: HF's Qwen2ForCausalLM.forward(labels=...)
shifts internally. train.get_batch's pre-shifted (x, y) pair would double-shift if passed as
input_ids/labels directly - get_lora_batch below passes labels=input_ids (the same tensor).

    python -m mtg_rag lora --purpose game_state --base qwen2.5-1.5b-instruct --steps 20 --dry-run
    python -m mtg_rag lora --purpose game_state --base qwen2.5-1.5b-instruct --steps 20
"""
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from . import registry
from .config import LORA_CHECKPOINT_EVERY, LORA_KEEP_LAST
from .lora_base import BASE_MODEL_IDS, _load_raw_base, extend_tokenizer_and_model
from .train import build_corpus, configure_optimizer, lr_at_step, pick_device, pick_dtype

LORA_PURPOSES = ("game_state", "deck_building")
DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODULES_TO_SAVE = ["embed_tokens", "lm_head"]


# ---------- model construction: base + extended tokenizer + LoRA adapter + freeze hook ----------


def _supports_ensure_weight_tying():
    import inspect
    return "ensure_weight_tying" in inspect.signature(LoraConfig.__init__).parameters


def build_lora_config(r=16, alpha=32, dropout=0.05, target_modules=None):
    kwargs = dict(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        target_modules=target_modules or list(DEFAULT_TARGET_MODULES),
        modules_to_save=list(MODULES_TO_SAVE), task_type="CAUSAL_LM",
    )
    # Tied embeddings (both offered Qwen2.5 sizes have tie_word_embeddings=True) + modules_to_save
    # can let the embed_tokens/lm_head copies drift apart during training without this flag -
    # only pass it if the installed peft version actually has it (see PLAN.md's A4 risk note).
    if _supports_ensure_weight_tying():
        kwargs["ensure_weight_tying"] = True
    return LoraConfig(**kwargs)


def _freeze_old_embedding_rows(model, old_vocab_len):
    """Backward hooks that zero the gradient for every row below old_vocab_len, on every
    backward pass, for both the input embedding and (if not weight-tied to it) the output
    projection. modules_to_save makes the whole embedding matrix *eligible* to train; this is
    what makes only the new MTG-symbol rows actually move. Returns the hook handles - remove
    them in a finally block once training ends, same hygiene train.py's capture_layer_stats
    already follows."""
    def make_hook(old_len):
        def hook(grad):
            grad = grad.clone()
            grad[:old_len] = 0
            return grad
        return hook

    handles = []
    input_weight = model.get_input_embeddings().weight
    handles.append(input_weight.register_hook(make_hook(old_vocab_len)))
    output_module = model.get_output_embeddings()
    if output_module is not None and output_module.weight is not input_weight:
        handles.append(output_module.weight.register_hook(make_hook(old_vocab_len)))
    return handles


def build_lora_model(base_model_id, lora_cfg=None, custom_symbols=None, gradient_checkpointing=True):
    """Loads the base model fresh (not via lora_base's resident-cache - that cache is for
    Compare's multi-adapter inference, not training, which needs its own uncached copy to
    mutate), extends its tokenizer/embeddings with MTG symbol tokens, wraps it in a peft
    adapter, and registers the embedding freeze hook. Returns (tokenizer, peft_model,
    old_vocab_len, new_token_ids, freeze_handles)."""
    if base_model_id not in BASE_MODEL_IDS:
        raise ValueError(f"unknown base_model_id {base_model_id!r}, must be one of {sorted(BASE_MODEL_IDS)}")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_id = BASE_MODEL_IDS[base_model_id]
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16)

    new_token_ids, old_vocab_len = extend_tokenizer_and_model(tokenizer, model, symbols=custom_symbols)

    peft_model = get_peft_model(model, lora_cfg or build_lora_config())
    if gradient_checkpointing:
        # Required for memory at 16GB VRAM on a frozen base: frozen weights don't reduce
        # backward-pass activation memory, only gradient-tensor memory. enable_input_require_grads
        # is needed alongside it specifically because the base's embedding output would
        # otherwise have requires_grad=False all the way through a frozen model, which breaks
        # gradient checkpointing's recomputation.
        peft_model.gradient_checkpointing_enable()
        peft_model.enable_input_require_grads()

    freeze_handles = _freeze_old_embedding_rows(peft_model, old_vocab_len)
    return tokenizer, peft_model, old_vocab_len, new_token_ids, freeze_handles


# ---------- domain-adaptive pretraining: corpus -> tokens -> batches ----------


def build_lora_corpus_ids(tokenizer, source="both", sample_size=None):
    text = build_corpus(source=source, sample_size=sample_size)
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def get_lora_batch(data, block_size, batch_size, device):
    """Same random-crop shape as train.get_batch, but returns one tensor, not (x, y) - HF's
    Qwen2ForCausalLM.forward(labels=...) shifts internally, so passing labels=input_ids (the
    same tensor returned here) is correct; passing train.get_batch's pre-shifted y would shift
    twice."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
    return x


# ---------- instruction-tuned SFT: (prompt, completion) -> masked labels ----------
#
# Not wired to a live dataset yet - no purpose has a datagen/*.py-produced JSONL file until
# Part B ships (see PLAN.md). The pieces below are real and ready for it: run_lora_train's
# mode="sft" path calls these the same way mode="pretrain" calls build_lora_corpus_ids/
# get_lora_batch above.


def encode_sft_pair(tokenizer, prompt, completion, block_size):
    """Mirrors train_sft.py's _encode_example exactly (same ignore_index=-100 prompt-masking),
    through the base model's chat template instead of a bare string template."""
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_ids = tokenizer.encode(completion, add_special_tokens=False)
    ids = (prompt_ids + completion_ids)[:block_size]
    labels = ([-100] * len(prompt_ids) + completion_ids)[:block_size]
    return ids, labels


def load_sft_examples(jsonl_path, prompt_field="prompt", completion_field="completion"):
    import json
    path = Path(jsonl_path)
    if not path.exists():
        raise ValueError(f"no SFT dataset at {jsonl_path!r} - run the relevant datagen/*.py script first")
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        examples.append((row[prompt_field], row[completion_field]))
    return examples


def get_sft_batch(encoded, block_size, batch_size, device):
    ix = torch.randint(len(encoded), (batch_size,)).tolist()
    chosen = [encoded[i] for i in ix]
    ids = torch.zeros(len(chosen), block_size, dtype=torch.long)
    labels = torch.full((len(chosen), block_size), -100, dtype=torch.long)
    for i, (row_ids, row_labels) in enumerate(chosen):
        n = len(row_ids)
        if n:
            ids[i, :n] = torch.tensor(row_ids, dtype=torch.long)
            labels[i, :n] = torch.tensor(row_labels, dtype=torch.long)
    if device.type == "cuda":
        ids, labels = ids.pin_memory().to(device, non_blocking=True), labels.pin_memory().to(device, non_blocking=True)
    else:
        ids, labels = ids.to(device), labels.to(device)
    return ids, labels


# ---------- pause/resume snapshots (mirrors train.py's save_resume_checkpoint/load_resume_checkpoint) ----------
#
# A LoRA snapshot bundles peft's own save_pretrained output (adapter weights + modules_to_save
# copies) with a separate torch.save of everything peft's save doesn't cover: optimizer state,
# scaler state, RNG state, and the step to resume from.


def save_lora_resume_checkpoint(run_id, step, peft_model, opt, scaler, keep_last):
    d = registry.resume_step_dir(run_id, step)
    d.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(d / "adapter"))
    torch.save(
        {
            "step": step,
            "optimizer_state_dict": opt.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        d / "train_state.pt",
    )
    registry.prune_resume_checkpoints(run_id, keep_last)


def load_lora_resume_checkpoint(run_id, step):
    return torch.load(registry.resume_step_dir(run_id, step) / "train_state.pt", map_location="cpu")


# ---------- the training loop ----------


@dataclass
class LoraTrainConfig:
    """Mirrors train.TrainConfig/train_sft.SftTrainConfig's device/dtype/optimizer/schedule
    knobs. lr sits well below train.py's 3e-4 pretraining rate and even train_sft.py's 1e-4 -
    a LoRA adapter on top of an already-fluent base needs much smaller nudges than training
    attention/MLP weights from scratch ever did. block_size/batch_size default lower than the
    from-scratch trainer's too: a 1.5B/3B-parameter forward+backward pass costs far more memory
    per token than this project's own tiny GPT."""

    batch_size: int = 4
    block_size: int = 512
    max_steps: int = 200
    grad_accum_steps: int = 4
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    eval_interval: int = 25
    eval_iters: int = 10
    device: torch.device = field(default_factory=lambda: pick_device("auto"))
    dtype: torch.dtype = None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = pick_dtype(self.device)


@torch.no_grad()
def evaluate_lora(model, val_data, cfg, mode="pretrain"):
    model.eval()
    losses = torch.zeros(cfg.eval_iters)
    for i in range(cfg.eval_iters):
        if mode == "pretrain":
            x = get_lora_batch(val_data, cfg.block_size, cfg.batch_size, cfg.device)
            labels = x
        else:
            x, labels = get_sft_batch(val_data, cfg.block_size, cfg.batch_size, cfg.device)
        out = model(input_ids=x, labels=labels)
        losses[i] = out.loss.item()
    model.train()
    return losses.mean().item()


def train_lora(
    model, train_data, val_data, cfg, run_id=None, log_every=5, should_stop=None, should_pause=None,
    mode="pretrain", checkpoint_every=None, keep_last_checkpoints=None, start_step=0, opt=None, scaler=None,
):
    """Shaped like train.train() (same should_stop/should_pause/checkpoint_every/start_step/
    opt/scaler resume hooks, same cooperative-cancellation convention), but the forward pass
    itself is HF's: model(input_ids=x, labels=labels).loss replaces this project's own
    GPT.forward's built-in masked cross-entropy. mode selects get_lora_batch (pretrain, labels
    = input_ids) vs. get_sft_batch (sft, labels pre-masked with -100 - see encode_sft_pair)."""
    checkpoint_every = LORA_CHECKPOINT_EVERY if checkpoint_every is None else checkpoint_every
    keep_last_checkpoints = LORA_KEEP_LAST if keep_last_checkpoints is None else keep_last_checkpoints

    model.to(cfg.device)
    if opt is None:
        opt = configure_optimizer(model, cfg.weight_decay, cfg.lr)
    if scaler is None:
        scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))

    model.train()
    t0 = time.time()
    for step in range(start_step, cfg.max_steps):
        if should_stop is not None and should_stop():
            break
        if should_pause is not None and should_pause():
            if run_id:
                save_lora_resume_checkpoint(run_id, step, model, opt, scaler, keep_last_checkpoints)
            break
        lr = lr_at_step(step, max_lr=cfg.lr, warmup_steps=cfg.warmup_steps, max_steps=cfg.max_steps, min_lr_ratio=cfg.min_lr_ratio)
        for group in opt.param_groups:
            group["lr"] = lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            if mode == "pretrain":
                x = get_lora_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
                labels = x
            else:
                x, labels = get_sft_batch(train_data, cfg.block_size, cfg.batch_size, cfg.device)
            with torch.autocast(device_type=cfg.device.type, dtype=cfg.dtype):
                out = model(input_ids=x, labels=labels)
                loss = out.loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            accum_loss += loss.item()

        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        if run_id and step % log_every == 0:
            registry.append_metric(run_id, {"step": step, "loss": accum_loss, "lr": lr, "elapsed_s": time.time() - t0, "grad_norm": grad_norm.item()})

        is_last = step == cfg.max_steps - 1
        if (step + 1) % cfg.eval_interval == 0 or is_last:
            val_loss = evaluate_lora(model, val_data, cfg, mode=mode)
            if run_id:
                registry.append_metric(run_id, {"step": step, "val_loss": val_loss})

        if run_id and checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_lora_resume_checkpoint(run_id, step + 1, model, opt, scaler, keep_last_checkpoints)

    return model


# ---------- orchestration ----------


def run_lora_train(
    purpose, base_model_id, mode="pretrain", source="both", sample_size=None, val_split=0.1,
    max_steps=200, run_id=None, should_stop=None, should_pause=None, device="auto",
    lr=None, warmup_steps=None, grad_clip=None, r=16, alpha=32, dropout=0.05,
    jsonl_path=None, checkpoint_every=None, keep_last_checkpoints=None,
):
    """End to end: build the LoRA-wrapped base model, train it (domain-adaptive or SFT), save a
    gen-lora run to the registry. Mirrors train.run_pretrain's mint->save-running->try/except->
    save-final shape; see that function for the "why write arch/train/tokenizer_ref before
    training starts" reasoning - a paused LoRA run needs the same early visibility."""
    if purpose not in LORA_PURPOSES:
        raise ValueError(f"purpose must be one of {LORA_PURPOSES}, got {purpose!r}")
    if mode not in ("pretrain", "sft"):
        raise ValueError(f"mode must be 'pretrain' or 'sft', got {mode!r}")

    run_id = run_id or registry.new_run_id("gen-lora")
    meta = {
        "kind": "gen-lora", "purpose": purpose, "status": "running",
        "base_model_id": base_model_id, "mode": mode, "device": device,
    }
    registry.save_run(run_id, meta=meta)

    try:
        tokenizer, model, old_vocab_len, new_token_ids, freeze_handles = build_lora_model(base_model_id)
        try:
            cfg = LoraTrainConfig(
                device=pick_device(device), max_steps=max_steps,
                **{k: v for k, v in {"lr": lr, "warmup_steps": warmup_steps, "grad_clip": grad_clip}.items() if v is not None},
            )

            if mode == "pretrain":
                ids = build_lora_corpus_ids(tokenizer, source=source, sample_size=sample_size)
                if len(ids) < cfg.block_size * 2:
                    raise RuntimeError(f"corpus from source={source!r} is only {len(ids)} tokens - is Elasticsearch ingested?")
                split = int((1 - val_split) * len(ids))
                train_data, val_data = ids[:split], ids[split:]
            else:
                examples = load_sft_examples(jsonl_path)
                if len(examples) < 20:
                    raise RuntimeError(f"only {len(examples)} SFT examples in {jsonl_path!r}")
                encoded = [encode_sft_pair(tokenizer, p, c, cfg.block_size) for p, c in examples]
                split = int((1 - val_split) * len(encoded))
                train_data, val_data = encoded[:split], encoded[split:]

            train_json = {
                "mode": mode, "max_steps": max_steps, "lr": cfg.lr, "batch_size": cfg.batch_size,
                "val_split": val_split, "warmup_steps": cfg.warmup_steps, "grad_clip": cfg.grad_clip,
                "grad_accum_steps": cfg.grad_accum_steps, "sample_size": sample_size, "source": source,
                "jsonl_path": jsonl_path, "r": r, "alpha": alpha, "dropout": dropout,
            }
            registry.save_run(
                run_id, meta=meta, train=train_json,
                tokenizer_ref={"base_model_id": base_model_id, "custom_tokens": new_token_ids, "old_vocab_len": old_vocab_len},
            )

            train_lora(
                model, train_data, val_data, cfg, run_id=run_id, should_stop=should_stop,
                should_pause=should_pause, mode=mode, checkpoint_every=checkpoint_every,
                keep_last_checkpoints=keep_last_checkpoints,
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
                with tempfile.TemporaryDirectory() as tmp_dir:
                    model.save_pretrained(tmp_dir)
                    registry.save_run(
                        run_id, meta={**meta, "status": final_status, "device": str(cfg.device)},
                        train=train_json,
                        tokenizer_ref={"base_model_id": base_model_id, "custom_tokens": new_token_ids, "old_vocab_len": old_vocab_len},
                        checkpoint_dir=tmp_dir,
                    )
                registry.prune_resume_checkpoints(run_id, keep_last=0)
        finally:
            for h in freeze_handles:
                h.remove()
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    return run_id


def resume_lora_train(
    run_id, max_steps=None, device=None, should_stop=None, should_pause=None,
    checkpoint_every=None, keep_last_checkpoints=None,
):
    """Continues a "paused" gen-lora run from its latest resume snapshot, in the same run
    directory. Mirrors train.resume_pretrain's shape - see that function for why re-pulling the
    training corpus from ES isn't guaranteed byte-identical (accepted, same non-determinism)."""
    run = registry.load_run(run_id)
    if run is None:
        raise ValueError(f"no run found: {run_id!r}")
    meta = run["meta"]
    if meta.get("status") != "paused":
        raise ValueError(f"run {run_id!r} has status {meta.get('status')!r}, not 'paused'")
    if run["train"] is None or run["tokenizer"] is None:
        raise ValueError(f"run {run_id!r} is missing train.json/tokenizer.json needed to resume")

    resume_step = registry.latest_resume_step(run_id)
    if resume_step is None:
        raise ValueError(f"run {run_id!r} has no resume snapshot to continue from")
    train_state = load_lora_resume_checkpoint(run_id, resume_step)

    train_cfg_saved = run["train"]
    base_model_id = meta["base_model_id"]
    tokenizer, base_model = _load_raw_base(base_model_id)
    adapter_dir = registry.resume_step_dir(run_id, resume_step) / "adapter"
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=True)
    old_vocab_len = run["tokenizer"]["old_vocab_len"]
    freeze_handles = _freeze_old_embedding_rows(model, old_vocab_len)

    try:
        cfg = LoraTrainConfig(
            device=pick_device(device or meta.get("device", "auto")),
            max_steps=max_steps if max_steps is not None else train_cfg_saved["max_steps"],
            batch_size=train_cfg_saved["batch_size"], lr=train_cfg_saved["lr"],
            warmup_steps=train_cfg_saved["warmup_steps"], grad_clip=train_cfg_saved["grad_clip"],
            grad_accum_steps=train_cfg_saved.get("grad_accum_steps", 4),
        )
        model.to(cfg.device)
        opt = configure_optimizer(model, 0.0, cfg.lr)
        opt.load_state_dict(train_state["optimizer_state_dict"])
        scaler = torch.amp.GradScaler(cfg.device.type, enabled=(cfg.dtype == torch.float16))
        scaler.load_state_dict(train_state["scaler_state_dict"])
        torch.set_rng_state(train_state["rng_state"])
        if train_state.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(train_state["cuda_rng_state"])

        meta = {**meta, "status": "running"}
        registry.save_run(run_id, meta=meta)

        mode = train_cfg_saved.get("mode", "pretrain")
        if mode == "pretrain":
            ids = build_lora_corpus_ids(tokenizer, source=train_cfg_saved.get("source", "both"), sample_size=train_cfg_saved.get("sample_size"))
            split = int((1 - train_cfg_saved["val_split"]) * len(ids))
            train_data, val_data = ids[:split], ids[split:]
        else:
            examples = load_sft_examples(train_cfg_saved["jsonl_path"])
            encoded = [encode_sft_pair(tokenizer, p, c, cfg.block_size) for p, c in examples]
            split = int((1 - train_cfg_saved["val_split"]) * len(encoded))
            train_data, val_data = encoded[:split], encoded[split:]

        train_lora(
            model, train_data, val_data, cfg, run_id=run_id, should_stop=should_stop,
            should_pause=should_pause, mode=mode, start_step=resume_step, opt=opt, scaler=scaler,
            checkpoint_every=checkpoint_every, keep_last_checkpoints=keep_last_checkpoints,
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
            with tempfile.TemporaryDirectory() as tmp_dir:
                model.save_pretrained(tmp_dir)
                registry.save_run(run_id, meta={**meta, "status": final_status}, checkpoint_dir=tmp_dir)
            registry.prune_resume_checkpoints(run_id, keep_last=0)
    except Exception as exc:
        registry.save_run(run_id, meta={**meta, "status": "error", "error": str(exc)})
        raise
    finally:
        for h in freeze_handles:
            h.remove()
    return run_id
