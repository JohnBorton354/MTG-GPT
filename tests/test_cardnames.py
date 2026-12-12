from mtg_rag.cardnames import anonymize_self_references, name_variants


def test_name_variants_plain_name():
    assert name_variants("Sol Ring") == ["Sol Ring"]


def test_name_variants_comma_short_name():
    assert name_variants("Narset, Enlightened Master") == ["Narset, Enlightened Master", "Narset"]


def test_name_variants_split_dfc_card():
    assert name_variants("Jace, Vryn's Prodigy // Jace, Telepath Unbound") == [
        "Jace, Vryn's Prodigy",
        "Jace",
    ]


def test_name_variants_drops_short_variants():
    # a short-name variant under MIN_VARIANT_LEN chars is dropped, not yielded
    assert name_variants("Ox, Ox") == ["Ox, Ox"]


def test_anonymize_masks_full_name():
    text = "Narset, Enlightened Master deals 3 damage to any target."
    assert anonymize_self_references("Narset, Enlightened Master", text) == (
        "{self} deals 3 damage to any target."
    )


def test_anonymize_masks_short_name():
    text = "Whenever Narset attacks, draw a card."
    assert anonymize_self_references("Narset, Enlightened Master", text) == (
        "Whenever {self} attacks, draw a card."
    )


def test_anonymize_respects_word_boundaries():
    # "Narset" should not match inside an unrelated longer word
    text = "The Narsetian ruins are ancient."
    assert anonymize_self_references("Narset, Enlightened Master", text) == text


def test_anonymize_noop_when_name_absent():
    text = "Flying, vigilance, deathtouch."
    assert anonymize_self_references("Sol Ring", text) == text
