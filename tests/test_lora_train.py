"""Offline tests for lora_train.py - tiny real Qwen2 model + tiny real fast tokenizer + real
peft LoraConfig/get_peft_model, no download/network needed. This is the "verify before
trusting" area PLAN.md's A4 risk section specifically flagged: modules_to_save makes the whole
embedding matrix nominally trainable, so _freeze_old_embedding_rows's backward hook is load-
bearing, not cosmetic - these tests exercise a real backward pass + optimizer step to confirm
it actually works, not just that the code runs."""
import torch
from peft import get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from mtg_rag.lora_train import (
    DEFAULT_TARGET_MODULES,
    _freeze_old_embedding_rows,
    build_lora_config,
    encode_sft_pair,
    get_lora_batch,
    get_sft_batch,
)

VOCAB_SIZE = 32


def _tiny_tokenizer(vocab_size=VOCAB_SIZE):
    vocab = {f"<v{i}>": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<v0>"))
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<v0>")


def _tiny_model(vocab_size=VOCAB_SIZE):
    cfg = Qwen2Config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg)


def _tiny_lora_setup(extra_tokens=3):
    """Mirrors build_lora_model's shape without going through lora_base.BASE_MODEL_IDS (which
    needs a real HF id) - same extend -> wrap -> freeze pipeline, tiny real pieces throughout."""
    from mtg_rag.lora_base import extend_tokenizer_and_model

    tokenizer = _tiny_tokenizer()
    model = _tiny_model(vocab_size=VOCAB_SIZE + extra_tokens + 8)  # some padding slack, like a real base
    symbols = [f"{{SYM{i}}}" for i in range(extra_tokens)]
    new_ids, old_vocab_len = extend_tokenizer_and_model(tokenizer, model, symbols=symbols)

    lora_cfg = build_lora_config(r=2, alpha=4, target_modules=["q_proj", "v_proj"])
    peft_model = get_peft_model(model, lora_cfg)
    handles = _freeze_old_embedding_rows(peft_model, old_vocab_len)
    return tokenizer, peft_model, old_vocab_len, new_ids, handles


def test_only_lora_and_new_embedding_rows_are_trainable_params():
    _tok, model, old_vocab_len, new_ids, handles = _tiny_lora_setup()
    try:
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert any("lora_" in n for n in trainable_names)
        # The base model's non-embedding weights (e.g. a q_proj not targeted by LoRA, or any
        # frozen linear layer) must not be trainable.
        assert not any("lora_" not in n and "modules_to_save" not in n and "original_module" not in n for n in trainable_names)
    finally:
        for h in handles:
            h.remove()


def test_backward_pass_zeros_gradient_for_old_embedding_rows():
    tokenizer, model, old_vocab_len, new_ids, handles = _tiny_lora_setup()
    try:
        device = torch.device("cpu")
        model.to(device)
        x = torch.randint(0, old_vocab_len, (2, 6))
        out = model(input_ids=x, labels=x)
        out.loss.backward()

        input_weight = model.get_input_embeddings().weight
        assert input_weight.grad is not None
        # Old rows must be exactly zeroed by the freeze hook...
        assert torch.all(input_weight.grad[:old_vocab_len] == 0)
        # ...while at least one new row has a nonzero gradient (new tokens never appeared in
        # this batch's input, but they're still logits targets via the tied lm_head - every
        # vocab row gets a gradient from cross-entropy's softmax over the whole vocabulary).
        assert torch.any(input_weight.grad[old_vocab_len:] != 0)
    finally:
        for h in handles:
            h.remove()


def test_optimizer_step_leaves_old_embedding_rows_unchanged():
    from mtg_rag.train import configure_optimizer

    tokenizer, model, old_vocab_len, new_ids, handles = _tiny_lora_setup()
    try:
        device = torch.device("cpu")
        model.to(device)
        opt = configure_optimizer(model, weight_decay=0.0, lr=1e-2)
        input_weight = model.get_input_embeddings().weight
        before = input_weight[:old_vocab_len].detach().clone()
        new_before = input_weight[old_vocab_len:].detach().clone()

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(0, old_vocab_len, (2, 6))
            out = model(input_ids=x, labels=x)
            out.loss.backward()
            opt.step()

        after = model.get_input_embeddings().weight[:old_vocab_len].detach()
        new_after = model.get_input_embeddings().weight[old_vocab_len:].detach()
        assert torch.equal(before, after)  # old rows frozen through real optimizer steps
        assert not torch.equal(new_before, new_after)  # new rows actually learned something
    finally:
        for h in handles:
            h.remove()


def test_get_lora_batch_returns_one_tensor_shaped_for_unshifted_labels():
    data = torch.arange(100)
    x = get_lora_batch(data, block_size=8, batch_size=4, device=torch.device("cpu"))
    assert x.shape == (4, 8)
    # every row must be a contiguous slice of `data` (not pre-shifted like train.get_batch's y)
    for row in x:
        start = row[0].item()
        assert torch.equal(row, data[start : start + 8])


def test_encode_sft_pair_masks_only_the_completion():
    tokenizer = _tiny_tokenizer()
    # apply_chat_template needs a chat_template set - a minimal one is enough for this test.
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    ids, labels = encode_sft_pair(tokenizer, "<v1> <v2>", "<v3> <v4>", block_size=20)
    prompt_len = len(tokenizer.encode("<v1> <v2>", add_special_tokens=False))
    assert labels[:prompt_len] == [-100] * prompt_len
    assert labels[prompt_len:] == tokenizer.encode("<v3> <v4>", add_special_tokens=False)
    assert ids[prompt_len:] == labels[prompt_len:]


def test_get_sft_batch_pads_with_ignore_index():
    encoded = [([1, 2, 3], [-100, -100, 3]), ([4, 5], [-100, 5])]
    ids, labels = get_sft_batch(encoded, block_size=5, batch_size=2, device=torch.device("cpu"))
    assert ids.shape == (2, 5) and labels.shape == (2, 5)
    assert torch.all(labels[:, 3:] == -100)  # padding region stays ignored


def test_default_target_modules_are_the_standard_qwen_projections():
    assert set(DEFAULT_TARGET_MODULES) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
