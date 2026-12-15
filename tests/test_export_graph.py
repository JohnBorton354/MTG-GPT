from mtg_rag.export_graph import _detect_themes, _extract_rule_refs, _rarity_bucket


def test_extract_rule_refs_finds_references():
    text = "See rule 702.19 for trample, and rule 120.3a for damage."
    assert _extract_rule_refs(text, "100.1") == ["120.3a", "702.19"]


def test_extract_rule_refs_excludes_self_reference():
    text = "Rule 702.19a is a subrule of 702.19."
    assert _extract_rule_refs(text, "702.19a") == ["702.19"]


def test_extract_rule_refs_handles_no_references():
    assert _extract_rule_refs("This rule has no citations at all.", "100.1") == []


def test_extract_rule_refs_handles_empty_text():
    assert _extract_rule_refs(None, "100.1") == []
    assert _extract_rule_refs("", "100.1") == []


def test_detect_themes_finds_lifegain_and_tokens():
    text = "Whenever a creature enters the battlefield under your control, you gain 1 life and create a 1/1 white Soldier creature token."
    assert _detect_themes(text) == ["Lifegain", "Tokens"]


def test_detect_themes_finds_spellslinger():
    assert _detect_themes("Whenever you cast an instant or sorcery spell, this creature deals 1 damage to any target.") == ["Spellslinger"]


def test_detect_themes_handles_no_match():
    assert _detect_themes("This creature has flying and vigilance.") == []


def test_detect_themes_handles_empty_text():
    assert _detect_themes(None) == []
    assert _detect_themes("") == []


def test_rarity_bucket_maps_the_four_named_rarities():
    assert _rarity_bucket("common") == ("Common", "C")
    assert _rarity_bucket("uncommon") == ("Uncommon", "U")
    assert _rarity_bucket("rare") == ("Rare", "R")
    assert _rarity_bucket("mythic") == ("Mythic Rare", "M")


def test_rarity_bucket_is_case_insensitive():
    assert _rarity_bucket("Common") == ("Common", "C")


def test_rarity_bucket_falls_back_to_other():
    assert _rarity_bucket("special") == ("Other", "X")
    assert _rarity_bucket("bonus") == ("Other", "X")
    assert _rarity_bucket(None) == ("Other", "X")
    assert _rarity_bucket("") == ("Other", "X")
