"""Offline tests for lora_base.extend_tokenizer_and_model - a tiny real Qwen2 model
(hidden_size=8, 1 layer, vocab_size=32) and a tiny real fast tokenizer, no download/network
needed. load_base_with_adapters itself stays untested here (it needs a real HF download), same
reasoning every other download-backed function in this project gets."""
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from mtg_rag.lora_base import extend_tokenizer_and_model

VOCAB_SIZE = 32


def _tiny_tokenizer(vocab_size=VOCAB_SIZE):
    vocab = {f"<v{i}>": i for i in range(vocab_size)}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<v0>"))
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<v0>")


def _tiny_model(tie_word_embeddings=True, vocab_size=VOCAB_SIZE):
    cfg = Qwen2Config(
        vocab_size=vocab_size, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=tie_word_embeddings,
    )
    return Qwen2ForCausalLM(cfg)


def test_new_tokens_get_mean_initialized_rows():
    tokenizer = _tiny_tokenizer()
    model = _tiny_model()
    old_len = len(tokenizer)
    mean_before = model.get_input_embeddings().weight[:old_len].mean(dim=0).detach().clone()

    new_ids, old_vocab_len = extend_tokenizer_and_model(tokenizer, model, symbols=["{W}", "{U}"])

    assert old_vocab_len == old_len
    assert len(new_ids) == 2
    for tid in new_ids:
        assert tid >= old_vocab_len
        row = model.get_input_embeddings().weight[tid]
        assert torch.allclose(row, mean_before, atol=1e-6)


def test_resize_only_happens_when_new_tokens_exceed_padded_slack():
    # vocab_size (40) already has slack above the tokenizer's real length (32), so one new
    # token should NOT trigger a resize at all.
    tokenizer = _tiny_tokenizer(vocab_size=32)
    model = _tiny_model(vocab_size=40)
    rows_before = model.get_input_embeddings().weight.shape[0]

    extend_tokenizer_and_model(tokenizer, model, symbols=["{W}"])

    assert model.get_input_embeddings().weight.shape[0] == rows_before == 40


def test_resize_triggers_once_slack_is_exhausted():
    tokenizer = _tiny_tokenizer(vocab_size=32)
    model = _tiny_model(vocab_size=32)  # no slack at all

    new_ids, old_vocab_len = extend_tokenizer_and_model(tokenizer, model, symbols=["{W}", "{U}", "{B}"])

    assert model.get_input_embeddings().weight.shape[0] == old_vocab_len + 3
    assert len(new_ids) == 3


def test_untied_embeddings_get_their_own_mean_init():
    tokenizer = _tiny_tokenizer()
    model = _tiny_model(tie_word_embeddings=False)
    old_len = len(tokenizer)
    out_mean_before = model.get_output_embeddings().weight[:old_len].mean(dim=0).detach().clone()

    new_ids, _ = extend_tokenizer_and_model(tokenizer, model, symbols=["{W}"])

    for tid in new_ids:
        row = model.get_output_embeddings().weight[tid]
        assert torch.allclose(row, out_mean_before, atol=1e-6)


def test_repeat_call_does_not_duplicate_already_added_tokens():
    tokenizer = _tiny_tokenizer()
    model = _tiny_model()
    first_ids, _ = extend_tokenizer_and_model(tokenizer, model, symbols=["{W}"])
    second_ids, old_vocab_len = extend_tokenizer_and_model(tokenizer, model, symbols=["{W}"])
    # "{W}" already exists from the first call, so the second call finds nothing new (its id is
    # below the *new* old_vocab_len, which has grown to include it).
    assert second_ids == []
    assert old_vocab_len == VOCAB_SIZE + len(first_ids)
