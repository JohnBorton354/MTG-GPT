"""Classify a question's purpose so it can be routed to the right component.

Single source of truth for the project's router, shared by the terminal CLI (ask.py/cli.py)
and the FastAPI backend (api.py) — both call into this module instead of keeping their own
copies of the heuristic. See PLAN.md for the full architecture:

    query ──► [this heuristic] ──┬─► card_info       Algorithm 1: card info & legality (no LLM)
                                  ├─► rules_lookup    Algorithm 2: official rule lookup (no LLM)
                                  ├─► card_rulings    Algorithm 3: card rulings lookup (no LLM)
                                  ├─► game_state       Large model 1: rules-interaction Q&A
                                  └─► deck_building    Large model 2: deck-building advice

Today this is a heuristic stub built on hints.extract(); PLAN.md Phase 2 replaces it with a
trained classifier (small transformer or linear head over embeddings) without changing the
call sites below, since they only depend on classify()'s return shape.
"""
import re

from . import hints as H

ROUTES = (
    "card_info",        # Algorithm 1: card info & legality
    "rules_lookup",     # Algorithm 2: official rule lookup
    "card_rulings",     # Algorithm 3: card rulings lookup
    "game_state",       # Large model 1: game state / rules-interaction Q&A
    "deck_building",    # Large model 2: deck-building advice
    "card_generation",  # Large model 3: generate a custom card from attributes
)

# The 3 algorithms are deterministic retrieval, never an LLM call; the 3 "large model" routes
# are reserved for questions that genuinely need generation rather than lookup.
NO_MODEL_ROUTES = frozenset({"card_info", "rules_lookup", "card_rulings"})
MODEL_ROUTES = frozenset({"game_state", "deck_building", "card_generation"})

RULINGS_RE = re.compile(r"\bruling", re.I)
GAME_STATE_RE = re.compile(
    r"\b(if|can i|what happens|stack|trigger|order|combat|block|resolve|interaction)\b", re.I
)
DECK_RE = re.compile(r"\b(deck|build|cut|include|swap|synergy|recommend|suggest|upgrade)\b", re.I)
CARDGEN_RE = re.compile(r"\b(generate|design|homebrew|invent|make up|custom card)\b", re.I)

# Used when a Retriever/vocab isn't available (e.g. Elasticsearch unreachable), so the
# glossary-term signal in hints.extract doesn't go completely dark.
FALLBACK_VOCAB = H.build_vocab([
    "trample", "deathtouch", "first strike", "double strike", "flying", "hexproof",
    "indestructible", "lifelink", "protection", "reach", "vigilance", "ward", "menace",
    "haste", "flash", "banding",
])


def classify_scores(query, hints):
    """Relative heuristic weight per route, normalized to sum to 1. Not true probabilities."""
    raw = dict.fromkeys(ROUTES, 0.1)  # small floor so no route ever shows a bare zero

    if hints.rule_ids or hints.sections:
        raw["rules_lookup"] += 3.0
    if hints.terms:
        raw["rules_lookup"] += 1.0
    if RULINGS_RE.search(query):
        raw["card_rulings"] += 3.0
    if hints.card_names:
        raw["card_info"] += 2.0
    if DECK_RE.search(query) or (hints.wants_cards and len(hints.card_names) != 1):
        raw["deck_building"] += 2.5
    if GAME_STATE_RE.search(query):
        raw["game_state"] += 2.5
    if hints.card_names and GAME_STATE_RE.search(query):
        raw["game_state"] += 1.0
    if CARDGEN_RE.search(query):
        raw["card_generation"] += 3.0

    total = sum(raw.values())
    return {k: round(v / total, 4) for k, v in raw.items()}


def classify(query, hints):
    """Returns (route, scores): route is the top-scoring key from classify_scores(query, hints)."""
    scores = classify_scores(query, hints)
    return max(scores, key=scores.get), scores
