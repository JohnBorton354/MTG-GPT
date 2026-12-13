"""Exercise Retriever + prompt building against a fake Elasticsearch client."""
import difflib

from mtg_rag import ask, retrieve
from mtg_rag.retrieve import Retriever, rrf

RULES = {
    "rule:702.19b": {"kind": "rule", "rule_id": "702.19b", "title": "Trample", "text": "Assign lethal damage to blockers first.", "examples": []},
    "rule:702.2c": {"kind": "rule", "rule_id": "702.2c", "title": "Deathtouch", "text": "1 damage from deathtouch is lethal.", "examples": []},
    "rule:702.2": {"kind": "rule", "rule_id": "702.2", "title": "Deathtouch", "text": "Deathtouch", "examples": []},
    "gloss:deathtouch": {"kind": "glossary", "title": "Deathtouch", "text": "See rule 702.2.", "see_rules": ["702.2"]},
}
CARDS = {
    "qb": {"name": "Questing Beast", "front_name": "Questing Beast", "short_name": "Questing Beast",
           "mana_cost": "{2}{G}{G}", "type_line": "Legendary Creature — Beast",
           "oracle_text": "Vigilance, deathtouch, haste", "rulings": ["(2019-10-04) Ruling text."]},
    "narset": {"name": "Narset, Enlightened Master", "front_name": "Narset, Enlightened Master",
               "short_name": "Narset", "mana_cost": "{4}{U}{U}", "type_line": "Legendary Creature — Human Wizard",
               "oracle_text": "Narset, Enlightened Master deals damage.", "rulings": []},
    "narset2": {"name": "Narset, Parter of Veils", "front_name": "Narset, Parter of Veils",
                "short_name": "Narset", "mana_cost": "{1}{U}{U}", "type_line": "Legendary Creature — Human Wizard",
                "oracle_text": "Each opponent can't draw more than one card each turn.", "rulings": []},
}
CARD = CARDS["qb"]  # kept for backward compat with the existing context-building test


def _field_value(card, field):
    return card["name"] if field == "name.raw" else card.get(field, "")


def _fuzzy_match(query_name):
    q = query_name.strip().lower()
    for cid, c in CARDS.items():
        if difflib.SequenceMatcher(None, q, c["name"].lower()).ratio() >= 0.8:
            return cid, c
    return None


class FakeES:
    def search(self, index, size=10, query=None, knn=None, source_excludes=None):
        if index == retrieve.CARDS_INDEX:
            if query and "term" in query:
                field, value = next(iter(query["term"].items()))
                matches = [(cid, c) for cid, c in CARDS.items() if _field_value(c, field).lower() == value]
                return {"hits": {"hits": [{"_id": cid, "_source": c} for cid, c in matches[:size]]}}
            if query and "match" in query:
                found = _fuzzy_match(query["match"]["name"]["query"])
                if found:
                    return {"hits": {"hits": [{"_id": found[0], "_source": found[1]}]}}
                return {"hits": {"hits": []}}
            hit = {"_id": "qb", "_source": CARDS["qb"]}
            return {"hits": {"hits": [hit] if knn or "bool" in (query or {}) else []}}
        order = ["rule:702.19b", "gloss:deathtouch"] if query else ["rule:702.2c", "rule:702.19b"]
        return {"hits": {"hits": [{"_id": i, "_source": RULES[i]} for i in order]}}

    def mget(self, index, ids, source_excludes=None):
        return {"docs": [{"_id": i, "found": i in RULES, "_source": RULES.get(i)} for i in ids]}


def test_lookup_card_short_name_and_fuzzy():
    r = Retriever.__new__(Retriever)  # skip __init__'s glossary vocab scan
    r.es = FakeES()

    # "Narset" is ambiguous (two cards share that short_name) - lookup_card still has to
    # return its one best guess rather than raise or return None, for every caller that
    # can't act on ambiguity itself (deck checks, the API, data-view).
    short = r.lookup_card("Narset")
    assert short["name"] == "Narset, Enlightened Master" and short["_exact"]

    fuzzy = r.lookup_card("Questing Beest")  # one-letter typo, no exact tier matches
    assert fuzzy["name"] == "Questing Beast" and not fuzzy["_exact"]

    assert r.lookup_card("Zzyzx") is None


def test_lookup_card_candidates_surfaces_ambiguity():
    r = Retriever.__new__(Retriever)
    r.es = FakeES()

    candidates = r.lookup_card_candidates("Narset")
    names = {c["name"] for c in candidates}
    assert names == {"Narset, Enlightened Master", "Narset, Parter of Veils"}

    # An unambiguous name still comes back as a single-item list, not a bare dict.
    assert [c["name"] for c in r.lookup_card_candidates("Questing Beast")] == ["Questing Beast"]
    assert r.lookup_card_candidates("Zzyzx") == []


def test_resolve_card_mentions_unambiguous_name_never_prompts():
    r = Retriever.__new__(Retriever)
    r.es = FakeES()
    prompts = []

    out = ask.resolve_card_mentions(r, "what does [[Questing Beast]] do", ask_fn=lambda msg: prompts.append(msg) or "1")
    assert prompts == []
    assert out == "what does [[Questing Beast]] do"


def test_resolve_card_mentions_prompts_and_rewrites_on_ambiguous_name():
    r = Retriever.__new__(Retriever)
    r.es = FakeES()
    prompts = []

    out = ask.resolve_card_mentions(r, "what does [[Narset]] do", ask_fn=lambda msg: prompts.append(msg) or "2")
    assert len(prompts) == 1  # prompted exactly once
    assert out == "what does [[Narset, Parter of Veils]] do"  # choice "2" -> second candidate
    assert "[[Narset]]" not in out


def test_resolve_card_mentions_falls_back_to_first_candidate_on_bad_input():
    r = Retriever.__new__(Retriever)
    r.es = FakeES()

    out = ask.resolve_card_mentions(r, "[[Narset]]?", ask_fn=lambda msg: "not-a-number")
    assert out == "[[Narset, Enlightened Master]]?"


def test_resolve_card_mentions_dedupes_repeated_mentions():
    r = Retriever.__new__(Retriever)
    r.es = FakeES()
    prompts = []

    ask.resolve_card_mentions(r, "[[Narset]] versus [[Narset]]", ask_fn=lambda msg: prompts.append(msg) or "1")
    assert len(prompts) == 1  # the same ambiguous name is only ever asked about once


def test_rrf_rewards_agreement():
    a = [{"_id": "x", "_source": {}}, {"_id": "y", "_source": {}}]
    b = [{"_id": "y", "_source": {}}, {"_id": "z", "_source": {}}]
    assert [d["_id"] for d in rrf(a, b)][0] == "y"


def test_retrieve_and_context(monkeypatch):
    monkeypatch.setattr(retrieve, "embed_query", lambda q: [0.0] * 384)
    monkeypatch.setattr(retrieve.helpers, "scan", lambda *a, **k: iter([{"_source": {"title": "Deathtouch"}}, {"_source": {"title": "Trample"}}]))
    r = Retriever(es=FakeES())

    out = r.retrieve("Does [[Questing Beast]] deathtouch work with trample? 702.19b")
    ids = [d.get("rule_id") or d["title"] for d in out["rules"]]
    assert ids[0] == "702.19b"            # typed rule number pinned first
    assert "702.2" in ids                 # pulled in via the glossary's see_rules
    assert len(ids) == len(set(ids))      # no duplicates
    assert out["hints"].terms == ["deathtouch", "trample"]
    assert out["cards"][0]["name"] == "Questing Beast"

    ctx = ask.build_context(out)
    assert "[702.19b] (Trample)" in ctx and "[[Questing Beast]]" in ctx and "Ruling (2019-10-04)" in ctx
