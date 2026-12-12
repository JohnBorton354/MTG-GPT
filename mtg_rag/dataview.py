"""Data-mode viewer: inspect how card name lookup resolves, and how training-time
self-reference masking transforms card text. The full ES index viewer/explainer (index
stats, sample docs, BM25 vs kNN vs RRF side by side) arrives with the Phase-2 CLI skeleton.

    python -m mtg_rag.dataview --lookup "Narset"
    python -m mtg_rag.dataview --show-masking "Narset, Enlightened Master"
"""
import argparse
import sys

from . import cardnames
from .retrieve import Retriever

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")  # card text has minus signs (-), em dashes, accents, etc.


def describe_lookup(card, queried_name):
    """Which of lookup_card's tiers (exact name / front_name / short_name / fuzzy) resolved this."""
    if card is None:
        return "no match"
    if not card.get("_exact", True):
        return "fuzzy match"
    n = queried_name.strip().lower()
    if card["name"].lower() == n:
        return "exact name"
    if card.get("front_name", "").lower() == n:
        return "front_name (DFC/split card front face)"
    if card.get("short_name", "").lower() == n:
        return "short_name (the 'called' name before a comma)"
    return "exact match (tier unclear)"


def show_lookup(retriever, name):
    card = retriever.lookup_card(name)
    print(f"'{name}' -> {describe_lookup(card, name)}")
    if card:
        print(f"  name: {card['name']}")
        print(f"  oracle_id (unique card ID): {card['_id']}")


def show_masking(retriever, name):
    card = retriever.lookup_card(name)
    if card is None:
        print(f"no card found for '{name}'")
        return
    before = card.get("oracle_text", "")
    after = cardnames.anonymize_self_references(card["name"], before)
    print(f"[[{card['name']}]] oracle_text before masking:\n{before}\n")
    print(f"after masking self-references with {{self}}:\n{after}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookup", help="resolve a card name to its unique ID, showing which lookup tier matched")
    ap.add_argument("--show-masking", help="show a card's oracle text before/after self-reference masking")
    args = ap.parse_args()

    retriever = Retriever()
    if args.lookup:
        show_lookup(retriever, args.lookup)
    if args.show_masking:
        show_masking(retriever, args.show_masking)
    if not args.lookup and not args.show_masking:
        ap.print_help()


if __name__ == "__main__":
    main()
