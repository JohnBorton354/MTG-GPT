from mtg_rag.ingest_cards import _type_parts


def test_type_parts_splits_supertype_type_subtype():
    card = {"type_line": "Legendary Creature — Human Wizard"}
    supertypes, types, subtypes = _type_parts(card)
    assert supertypes == ["Legendary"]
    assert types == ["Creature"]
    assert subtypes == ["Human", "Wizard"]


def test_type_parts_handles_no_subtype():
    card = {"type_line": "Instant"}
    supertypes, types, subtypes = _type_parts(card)
    assert supertypes == []
    assert types == ["Instant"]
    assert subtypes == []


def test_type_parts_pools_across_faces():
    card = {"card_faces": [{"type_line": "Creature — Human"}, {"type_line": "Creature — Zombie"}]}
    supertypes, types, subtypes = _type_parts(card)
    assert types == ["Creature"]
    assert subtypes == ["Human", "Zombie"]
