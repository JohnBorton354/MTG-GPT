"""Tests that need no Elasticsearch, model download, or API key."""
from mtg_rag.deck import check_deck, copy_limit, parse_decklist
from mtg_rag.hints import build_vocab, extract
from mtg_rag.parse_rules import parse

SAMPLE = """Magic: The Gathering Comprehensive Rules

These rules are effective as of June 19, 2026.

Contents

1. Game Concepts
100. General
7. Additional Rules
702. Keyword Abilities
Glossary
Credits

1. Game Concepts

100. General

100.1. These Magic rules apply to any Magic game with two or more players.

100.2a In constructed play (a way of playing in which each player creates their own deck ahead of time), each deck must contain at least sixty cards.
Example: A deck of 59 cards is not legal.

7. Additional Rules

702. Keyword Abilities

702.19. Trample

702.19a Trample is a static ability that modifies the rules for assigning an attacking creature's combat damage.

702.19b The controller of an attacking creature with trample first assigns damage to the creature(s) blocking it.
This continues on a second line.

Glossary

Deathtouch
A keyword ability that causes damage dealt by an object to be especially effective. See rule 702.2, "Deathtouch."

First Strike
A keyword ability that alters the combat damage step. See rule 702.7, "First Strike."

Trample
A keyword ability that modifies how combat damage is assigned. See rule 702.19, "Trample."

Credits

Magic: The Gathering Original Game Design: Richard Garfield
"""


def test_parse_rules_and_glossary():
    rules, glossary = parse(SAMPLE)
    ids = [r["rule_id"] for r in rules]
    assert ids == ["100.1", "100.2a", "702.19", "702.19a", "702.19b"]

    r = {x["rule_id"]: x for x in rules}
    assert r["100.2a"]["parent_id"] == "100.2"
    assert r["100.2a"]["examples"] == ["A deck of 59 cards is not legal."]
    assert r["702.19b"]["title"] == "Trample"           # inherited from 702.19
    assert r["702.19b"]["section"] == "702. Keyword Abilities"
    assert r["702.19b"]["text"].endswith("second line.")
    assert r["100.1"]["title"] is None                  # long sentence, not a title
    assert r["100.1"]["effective_date"] == "June 19, 2026"

    g = {x["title"]: x for x in glossary}
    assert set(g) == {"Deathtouch", "First Strike", "Trample"}
    assert g["Trample"]["see_rules"] == ["702.19"]


def test_extract_hints():
    vocab = build_vocab(["Deathtouch", "First Strike", "Strike", "Trample", "Ability", "Abandon (Obsolete)"])
    h = extract("Does [[Questing Beast]] with deathtouch and trample beat first strike? See 702.19b in EDH", vocab)
    assert h.card_names == ["Questing Beast"]
    assert h.rule_ids == ["702.19b"]
    assert h.terms == ["first strike", "deathtouch", "trample"]   # longest first, 'strike' consumed
    assert h.format == "commander"
    assert "903" in h.sections
    assert h.wants_cards
    assert "ability" not in vocab and "abandon" in vocab


def test_extract_ignores_card_names_for_terms():
    h = extract("what does [[Trample Pal]] do", build_vocab(["Trample"]))
    assert h.terms == []


def test_parse_decklist_formats():
    text = """Commander
1 Atraxa, Praetors' Voice

Deck
1x Sol Ring (CMM) 400
4 Lightning Bolt
SB: 2 Duress
// comment
Maybeboard
1 Not Counted
"""
    e = parse_decklist(text)
    assert [(x.count, x.name, x.zone) for x in e] == [
        (1, "Atraxa, Praetors' Voice", "commander"),
        (1, "Sol Ring", "main"),
        (4, "Lightning Bolt", "main"),
        (2, "Duress", "side"),
    ]


def _card(name, ci=(), type_line="Instant", text="", legal=("commander", "modern")):
    return {"name": name, "color_identity": list(ci), "type_line": type_line, "oracle_text": text,
            "legal_formats": list(legal), "banned_formats": [], "restricted_formats": []}


def test_copy_limit():
    assert copy_limit(_card("Forest", type_line="Basic Land — Forest"), 4) is None
    assert copy_limit(_card("Relentless Rats", text="A deck can have any number of cards named Relentless Rats."), 4) is None
    assert copy_limit(_card("Seven Dwarves", text="A deck can have up to seven cards named Seven Dwarves."), 4) == 7
    assert copy_limit(_card("Bolt"), 4) == 4


def test_check_commander_deck():
    db = {
        "Atraxa": _card("Atraxa", ci="WUBG"),
        "Lightning Bolt": _card("Lightning Bolt", ci="R"),
        "Swords": _card("Swords", ci="W"),
        "Forest": _card("Forest", ci="G", type_line="Basic Land — Forest"),
    }
    entries = parse_decklist("Commander\n1 Atraxa\nDeck\n1 Lightning Bolt\n2 Swords\n96 Forest\n")
    rep = check_deck(entries, "commander", lambda n: db.get(n))
    msgs = " | ".join(i.message for i in rep.issues)
    assert not rep.legal
    assert "outside the commander's color identity (R)" in msgs
    assert "2 copies of Swords (limit 1)" in msgs
    assert "Forest" not in msgs                       # basics are exempt
    assert "Deck has 100" not in msgs                  # 1 + 1 + 2 + 96 = 100


def test_check_constructed_minimum_and_ban():
    banned = _card("Bad Card")
    banned["banned_formats"] = ["modern"]
    db = {"Bad Card": banned, "Bolt": _card("Bolt")}
    rep = check_deck(parse_decklist("4 Bolt\n1 Bad Card\nSideboard\n16 Bolt"), "modern", db.get)
    msgs = " | ".join(i.message for i in rep.issues)
    assert "banned in modern" in msgs
    assert "minimum is 60" in msgs
    assert "Sideboard has 16" in msgs
