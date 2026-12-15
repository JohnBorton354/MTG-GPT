from mtg_rag.hints import Hints
from mtg_rag.route import MODEL_ROUTES, NO_MODEL_ROUTES, ROUTES, classify, classify_scores


def test_rule_reference_routes_to_rules_lookup():
    h = Hints(rule_ids=["702.19b"])
    purpose, scores = classify("what does rule 702.19b say", h)
    assert purpose == "rules_lookup"
    assert set(scores) == set(ROUTES)


def test_card_name_only_routes_to_card_info():
    h = Hints(card_names=["Sol Ring"], wants_cards=False)
    purpose, _ = classify("[[Sol Ring]]", h)
    assert purpose == "card_info"


def test_ruling_language_routes_to_card_rulings():
    h = Hints(card_names=["Sol Ring"], wants_cards=False)
    purpose, _ = classify("any rulings on [[Sol Ring]]", h)
    assert purpose == "card_rulings"


def test_combat_interaction_language_routes_to_game_state():
    h = Hints(card_names=["Questing Beast"], wants_cards=False)
    purpose, _ = classify("if I block with [[Questing Beast]], what happens in combat?", h)
    assert purpose == "game_state"


def test_deck_building_language_routes_to_deck_building():
    h = Hints(wants_cards=True)
    purpose, _ = classify("what should I cut from my deck to improve synergy?", h)
    assert purpose == "deck_building"


def test_generation_language_routes_to_card_generation():
    h = Hints(wants_cards=True)
    purpose, _ = classify("generate a custom card for me", h)
    assert purpose == "card_generation"


def test_no_hints_defaults_to_small_uniform_scores():
    h = Hints()
    purpose, scores = classify("hello", h)
    assert purpose in ROUTES
    assert all(v > 0 for v in scores.values())


def test_no_model_and_model_routes_partition_all_routes():
    assert NO_MODEL_ROUTES | MODEL_ROUTES == set(ROUTES)
    assert NO_MODEL_ROUTES & MODEL_ROUTES == set()


def test_classify_scores_sum_to_one():
    h = Hints(rule_ids=["702.19b"])
    scores = classify_scores("what does rule 702.19b say", h)
    # each score is individually rounded to 4dp, so the sum can be off by a few 1e-4s
    assert abs(sum(scores.values()) - 1.0) < 1e-3
