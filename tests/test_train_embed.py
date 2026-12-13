"""Pure-function tests for train_embed.py's pair construction - no Elasticsearch, same reasoning
test_cardnames.py uses: iter_card_pairs/iter_rule_pairs themselves stay untested, same as their
train.py counterparts (helpers.scan's scroll protocol isn't realistically fakeable the lightweight
way retrieve.py's direct es.search calls are in test_retrieval_flow.py)."""
from mtg_rag.train_embed import _card_pair, _rule_pair


def test_card_pair_masks_only_the_positive_side():
    anchor, positive = _card_pair(
        "Sol Ring", "Artifact", "{T}: Add {C}{C}.", ["Sol Ring doesn't untap during your untap step."]
    )
    assert anchor == "Sol Ring. Artifact"
    assert "Sol Ring" not in positive
    assert "{self}" in positive


def test_card_pair_handles_no_rulings():
    anchor, positive = _card_pair("Lightning Bolt", "Instant", "Lightning Bolt deals 3 damage to any target.", [])
    assert anchor == "Lightning Bolt. Instant"
    assert "Lightning Bolt" not in positive
    assert "deals 3 damage" in positive


def test_rule_pair_masks_title_out_of_its_own_text():
    anchor, positive = _rule_pair("Trample", "702.19. Trample is a static ability.")
    assert anchor == "Trample"
    assert "Trample" not in positive
    assert "{self}" in positive


def test_rule_pair_with_no_self_mention_is_unchanged_besides_stripping():
    anchor, positive = _rule_pair("Flying", "  704.5j. A permanent is in the void.  ")
    assert anchor == "Flying"
    assert positive == "704.5j. A permanent is in the void."
