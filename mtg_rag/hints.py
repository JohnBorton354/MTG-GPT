"""Pull search keywords out of a free-text prompt.

Pure functions (no Elasticsearch) so they're easy to unit test.
"""
import re
from dataclasses import dataclass, field

RULE_ID_RE = re.compile(r"\b(\d{3}\.\d+[a-z]?)\b")          # 702.19b
RULE_SECTION_RE = re.compile(r"\brules?\s+(\d{3})\b", re.I)  # "rule 903"
CARD_RE = re.compile(r"\[\[([^\[\]]+)\]\]")                  # [[Sol Ring]]

FORMAT_ALIASES = {
    "edh": "commander", "cedh": "commander", "commander": "commander",
    "standard": "standard", "pioneer": "pioneer", "modern": "modern", "legacy": "legacy",
    "vintage": "vintage", "pauper": "pauper", "brawl": "brawl", "historic": "historic",
    "timeless": "timeless", "alchemy": "alchemy", "explorer": "explorer",
    "oathbreaker": "oathbreaker", "premodern": "premodern", "penny": "penny",
}
# Comprehensive Rules sections tied to a play mode.
FORMAT_SECTIONS = {"commander": ["903"], "two-headed giant": ["810"]}

CARD_INTENT_RE = re.compile(
    r"\b(deck|decks|card|cards|suggest|recommend|build|synergy|combo|include|swap|replace|cut)\b", re.I
)

# Glossary terms too generic to be useful as keyword boosts.
GENERIC_TERMS = {
    "ability", "card", "cards", "player", "players", "turn", "game", "target", "spell",
    "object", "effect", "control", "controller", "owner", "cost", "color", "colors",
    "deck", "hand", "life", "mana", "draw", "counter", "damage", "permanent", "source",
}


@dataclass
class Hints:
    rule_ids: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    terms: list = field(default_factory=list)       # glossary / keyword-ability names found
    card_names: list = field(default_factory=list)  # from [[...]]
    format: str | None = None
    wants_cards: bool = False


def normalize_term(term):
    """'Abandon (Obsolete)' -> 'abandon'; 'Deathtouch' -> 'deathtouch'."""
    return re.sub(r"\s*\(.*?\)\s*", " ", term).strip().lower()


def build_vocab(glossary_titles):
    """Longest terms first so 'first strike' wins over 'strike'."""
    vocab = {normalize_term(t) for t in glossary_titles}
    vocab = {t for t in vocab if len(t) >= 3 and t not in GENERIC_TERMS}
    return sorted(vocab, key=len, reverse=True)


def extract(query, vocab=(), max_terms=8):
    h = Hints()
    h.rule_ids = list(dict.fromkeys(RULE_ID_RE.findall(query)))
    h.sections = list(dict.fromkeys(RULE_SECTION_RE.findall(query)))
    h.card_names = [n.strip() for n in CARD_RE.findall(query)]

    # Match vocabulary against the prompt with card names removed (a card called
    # "Lifelink Pal" shouldn't count as asking about lifelink).
    text = CARD_RE.sub(" ", query).lower()
    for term in vocab:
        if len(h.terms) >= max_terms:
            break
        pattern = r"(?<![\w-])" + re.escape(term) + r"(?:s|es)?(?![\w-])"
        if re.search(pattern, text):
            h.terms.append(term)
            text = re.sub(pattern, " ", text)  # consume the span

    for word in re.findall(r"[a-z]+", query.lower()):
        if word in FORMAT_ALIASES:
            h.format = FORMAT_ALIASES[word]
            break
    for phrase, secs in FORMAT_SECTIONS.items():
        if phrase == h.format or phrase in query.lower():
            h.sections += [s for s in secs if s not in h.sections]

    h.wants_cards = bool(h.card_names) or bool(CARD_INTENT_RE.search(query))
    return h
