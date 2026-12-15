"""The one place "what a base model + extended tokenizer looks like" is defined - imported by
the LoRA trainer (lora_train.py) and the Compare scorer (lora_compare.py) so token-id
assignment stays identical everywhere a run is loaded. See PLAN.md Phase 2.5 / CLAUDE.md for
why this exists: game_state/deck_building run a LoRA adapter on a public pretrained base
instead of a from-scratch model, with MTG-symbol tokens added to that base's tokenizer.
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .ingest_symbology import symbol_strings

BASE_MODEL_IDS = {
    "qwen2.5-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",  # Apache-2.0, default
    "qwen2.5-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",  # Qwen Research License (non-commercial), opt-in
}

# Keyed by base_model_id (not the HF id) so a run's meta.json choice maps straight to this
# cache's key. Module-level: one resident copy of each base model per process, shared across
# every adapter that uses it - never reloaded per adapter (see load_base_with_adapters).
_BASE_CACHE: dict[str, tuple] = {}


def _load_raw_base(base_model_id, dtype=None):
    if base_model_id not in BASE_MODEL_IDS:
        raise ValueError(f"unknown base_model_id {base_model_id!r}, must be one of {sorted(BASE_MODEL_IDS)}")
    if base_model_id not in _BASE_CACHE:
        hf_id = BASE_MODEL_IDS[base_model_id]
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype or torch.bfloat16)
        _BASE_CACHE[base_model_id] = (tokenizer, model)
    return _BASE_CACHE[base_model_id]


def extend_tokenizer_and_model(tokenizer, model, symbols=None):
    """Adds MTG symbol tokens via tokenizer.add_tokens(...). A base model's vocab_size is
    usually padded somewhat above its tokenizer's real length for exactly this kind of
    extension - resize_token_embeddings is only called if the new tokens don't already fit in
    that slack (calling it unconditionally risks *shrinking* the table down to the tokenizer's
    new length if they do fit, discarding padding rows for no benefit). Mean-inits every
    genuinely-new row (the existing rows' average, not random) - new tokens start
    in-distribution instead of as noise on step 0, for both the input embedding and (if not
    tied to it) the output projection. Returns (new_token_ids, old_vocab_len); old_vocab_len is
    the freeze boundary a gradient-masking hook needs to only ever train those new rows."""
    symbols = list(symbols) if symbols is not None else symbol_strings()
    old_vocab_len = len(tokenizer)
    tokenizer.add_tokens(symbols)
    new_vocab_len = len(tokenizer)

    input_embeddings = model.get_input_embeddings()
    if new_vocab_len > input_embeddings.weight.shape[0]:
        model.resize_token_embeddings(new_vocab_len)
        input_embeddings = model.get_input_embeddings()

    new_token_ids = sorted({
        tid for s in symbols
        if (tid := tokenizer.convert_tokens_to_ids(s)) is not None and tid >= old_vocab_len
    })

    with torch.no_grad():
        mean_row = input_embeddings.weight[:old_vocab_len].mean(dim=0)
        for tid in new_token_ids:
            input_embeddings.weight[tid] = mean_row
        if not model.config.tie_word_embeddings:
            output_embeddings = model.get_output_embeddings()
            mean_out_row = output_embeddings.weight[:old_vocab_len].mean(dim=0)
            for tid in new_token_ids:
                output_embeddings.weight[tid] = mean_out_row

    return new_token_ids, old_vocab_len


def load_base_with_adapters(base_model_id, run_ids_and_adapter_dirs):
    """run_ids_and_adapter_dirs: an ordered list of (run_id, adapter_dir) pairs, every one
    sharing base_model_id. Loads (or reuses the cached) base model exactly once, wraps it in a
    peft.PeftModel for the first adapter, and .load_adapter()s every subsequent one onto that
    same resident model - this is what lora_compare.py calls for Compare's hot-swap scoring,
    never a fresh full-model load per adapter. Returns (tokenizer, peft_model); call
    peft_model.set_adapter(run_id) to select which adapter is active before generating."""
    tokenizer, base_model = _load_raw_base(base_model_id)
    peft_model = None
    for run_id, adapter_dir in run_ids_and_adapter_dirs:
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base_model, adapter_dir, adapter_name=run_id)
        else:
            peft_model.load_adapter(adapter_dir, adapter_name=run_id)
    return tokenizer, peft_model
