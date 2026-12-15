"""Pure-function tests for train_sft.py's prompt/completion builders - no Elasticsearch, same
reasoning test_train_embed.py uses for _card_pair/_rule_pair: iter_sft_examples itself stays
untested, same as its train_embed.py/train_dpo.py counterparts."""
import json

from mtg_rag.tokenizer import CharTokenizer
from mtg_rag.train_sft import (
    _card_completion,
    _card_prompt,
    _encode_masked_example,
    build_masked_sft_examples,
)


def test_card_prompt_renders_all_given_fields():
    prompt = _card_prompt("{2}{W}", "Creature — Human Cleric", ["W"], ["Flying", "Lifelink"])
    assert "Mana cost: {2}{W}" in prompt
    assert "Type: Creature — Human Cleric" in prompt
    assert "Colors: W" in prompt
    assert "Keywords: Flying, Lifelink" in prompt
    assert prompt.endswith("Card:\n")


def test_card_prompt_falls_back_for_missing_fields():
    prompt = _card_prompt()
    assert "Mana cost: any" in prompt
    assert "Type: any" in prompt
    assert "Colors: colorless" in prompt
    assert "Keywords: none" in prompt


def test_card_completion_never_contains_the_name():
    completion = _card_completion("Sol Ring", "Sol Ring doesn't untap during your untap step.")
    assert "Sol Ring" not in completion
    assert "{self}" in completion


def _tiny_tokenizer():
    return CharTokenizer.from_text("Mana cost: {1}\nType: Artifact\nColors: colorless\nany none\nCard:\n")


def test_encode_masked_example_masks_the_whole_prompt():
    tok = _tiny_tokenizer()
    prompt = "Card:\n"
    completion = "Type: Artifact"
    ids, labels = _encode_masked_example(tok, prompt, completion, [(6, 14)], block_size=64)
    prompt_len = len(tok.encode(prompt))
    assert labels[:prompt_len] == [-100] * prompt_len
    assert len(ids) == len(labels)


def test_encode_masked_example_only_reveals_the_given_spans():
    tok = _tiny_tokenizer()
    prompt = "Card:\n"
    completion = "Type: Artifact"  # "Artifact" is chars [6:14) - the only genuinely-missing field
    ids, labels = _encode_masked_example(tok, prompt, completion, [(6, 14)], block_size=64)
    prompt_len = len(tok.encode(prompt))
    completion_labels = labels[prompt_len:]
    completion_ids = tok.encode(completion)
    # "Type: " (chars 0:6) is given context, copied verbatim - no loss on it.
    assert completion_labels[:6] == [-100] * 6
    # "Artifact" (chars 6:14) is what was actually missing - real loss there.
    assert completion_labels[6:14] == completion_ids[6:14]


def test_encode_masked_example_reveals_multiple_disjoint_spans():
    tok = _tiny_tokenizer()
    completion = "Type: Artifact Colors: colorless"
    spans = [(6, 14), (23, 33)]  # "Artifact" and "colorless"
    _, labels = _encode_masked_example(tok, "Card:\n", completion, spans, block_size=128)
    prompt_len = len(tok.encode("Card:\n"))
    completion_labels = labels[prompt_len:]
    completion_ids = tok.encode(completion)
    revealed_positions = {i for start, end in spans for i in range(start, end)}
    for i, (label, cid) in enumerate(zip(completion_labels, completion_ids)):
        assert label == (cid if i in revealed_positions else -100)


def test_build_masked_sft_examples_round_trips_jsonl(tmp_path):
    path = tmp_path / "card_masking.jsonl"
    rows = [
        {"prompt": "p1", "completion": "c1", "missing_spans": [[0, 1]], "oracle_id": "a"},
        {"prompt": "p2", "completion": "c2", "missing_spans": [[0, 2], [3, 4]], "oracle_id": "b"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    examples = build_masked_sft_examples(path)
    assert examples == [
        ("p1", "c1", [(0, 1)]),
        ("p2", "c2", [(0, 2), (3, 4)]),
    ]


def test_build_masked_sft_examples_respects_sample_size(tmp_path):
    path = tmp_path / "card_masking.jsonl"
    rows = [{"prompt": f"p{i}", "completion": "c", "missing_spans": [], "oracle_id": str(i)} for i in range(10)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    assert len(build_masked_sft_examples(path, sample_size=3)) == 3


def test_build_masked_sft_examples_errors_on_missing_file(tmp_path):
    try:
        build_masked_sft_examples(tmp_path / "nope.jsonl")
        assert False, "expected ValueError"
    except ValueError:
        pass
