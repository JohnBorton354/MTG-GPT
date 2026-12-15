"""Pure-function tests for datagen/card_masking.py - no Elasticsearch. iter_cards itself stays
untested, same reasoning every other ES-scan-backed function in this project gets (e.g.
train_sft.iter_sft_examples); build_dataset's split/holdout logic is tested by monkeypatching
iter_cards to a fixed in-memory list instead."""
import random

from datagen import card_masking as cm

SOL_RING = {
    "oracle_id": "sol-ring-1", "name": "Sol Ring", "mana_cost": "{1}",
    "type_line": "Artifact", "colors": [], "keywords": [],
    "oracle_text": "{T}: Add {C}{C}.",
}
NARSET = {
    "oracle_id": "narset-1", "name": "Narset, Enlightened Master", "mana_cost": "{3}{U}{U}",
    "type_line": "Legendary Creature — Human Monk", "colors": ["U"], "keywords": ["Flying"],
    "oracle_text": "Flying\nWhenever Narset, Enlightened Master attacks, exile cards from the top of your library.",
}
LAND = {"oracle_id": "land-1", "name": "Forest", "mana_cost": "", "type_line": "Basic Land — Forest", "colors": [], "keywords": [], "oracle_text": "{T}: Add {G}."}


def test_present_fields_skips_empty_values():
    assert cm._present_fields(SOL_RING) == ["mana_cost", "type_line", "oracle_text"]
    assert cm._present_fields(LAND) == ["type_line", "oracle_text"]


def test_present_fields_includes_everything_narset_has():
    assert cm._present_fields(NARSET) == ["mana_cost", "type_line", "colors", "keywords", "oracle_text"]


def test_build_variant_never_mentions_the_card_name():
    rng = random.Random(0)
    for _ in range(20):
        row = cm._build_variant(NARSET, rng)
        assert "Narset" not in row["prompt"]
        assert "Narset" not in row["completion"]


def test_build_variant_prompt_uses_missing_sentinel_for_masked_fields():
    rng = random.Random(1)
    row = cm._build_variant(NARSET, rng)
    for field in row["missing_fields"]:
        assert cm.MISSING in row["prompt"]
    # every present-but-not-missing field keeps its real rendering in the prompt
    kept = [f for f in cm._present_fields(NARSET) if f not in row["missing_fields"]]
    for field in kept:
        if field == "oracle_text":
            continue  # anonymized, can't substring-match the raw oracle text
        assert cm.FIELD_LABELS[field] in row["prompt"]


def test_build_variant_completion_has_real_values_and_correct_spans():
    rng = random.Random(2)
    row = cm._build_variant(NARSET, rng)
    completion = row["completion"]
    assert cm.MISSING not in completion  # completion always reveals every field for real
    for field, (start, end) in zip(row["missing_fields"], row["missing_spans"]):
        span_text = completion[start:end]
        if field == "colors":
            assert span_text == ", ".join(NARSET["colors"])
        elif field == "keywords":
            assert span_text == ", ".join(NARSET["keywords"])
        elif field != "oracle_text":  # oracle_text is anonymized, compared in the next test
            assert span_text == str(NARSET[field])


def test_build_variant_oracle_text_span_is_anonymized():
    rng = random.Random(3)
    for _ in range(20):
        row = cm._build_variant(NARSET, rng)
        if "oracle_text" not in row["missing_fields"]:
            continue
        idx = row["missing_fields"].index("oracle_text")
        start, end = row["missing_spans"][idx]
        assert "{self}" in row["completion"][start:end]
        return
    raise AssertionError("oracle_text was never selected as missing across 20 tries")


def test_build_variant_returns_none_when_too_few_fields_present():
    sparse = {"oracle_id": "x", "name": "X", "mana_cost": "", "type_line": "Land", "colors": [], "keywords": [], "oracle_text": ""}
    rng = random.Random(0)
    assert cm._build_variant(sparse, rng) is None


def test_build_dataset_splits_before_generating_variants(monkeypatch):
    import copy

    # 30 independent cards (copied, not shared references) - duplicated content is fine, but
    # each needs its own oracle_id and its own dict so mutating one never affects another.
    templates = [SOL_RING, NARSET, LAND] * 10
    cards = [{**copy.deepcopy(c), "oracle_id": f"{c['oracle_id']}-{i}"} for i, c in enumerate(templates)]
    monkeypatch.setattr(cm, "iter_cards", lambda es: iter(cards))

    rows, holdout_ids = cm.build_dataset(variants_per_card=2, holdout_frac=0.2, seed=0, es=object())

    row_ids = {r["oracle_id"] for r in rows}
    assert row_ids.isdisjoint(holdout_ids)  # no card appears in both the trained set and holdout
    assert len(holdout_ids) == 6  # 20% of 30
    assert len(rows) <= 2 * (30 - 6)  # at most variants_per_card rows per trainable card
