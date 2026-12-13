"""Ask rules / deck-building questions, grounded in retrieved rules + cards.

No hosted LLM: answers come from retrieval (always shown), plus - once one is trained -
a local self-trained model for purposes that need generation (route.MODEL_ROUTES). Until
then, those purposes just report that no trained model exists yet (see route.py/registry.py).

    python -m mtg_rag.ask "Does [[Questing Beast]] deathtouch work with trample? 702.19"
    python -m mtg_rag.ask --deck my_deck.txt "What should I cut?"   # format defaults to commander
    python -m mtg_rag.ask                                           # interactive
"""
import argparse
from pathlib import Path

from . import hints, registry, route
from .deck import check_deck, parse_decklist
from .retrieve import Retriever

# Commander is the only supported format for now (reduces the deck-building model's training
# scope); deck.py's FORMAT_RULES already supports others, for when this gets extended later.
DEFAULT_FORMAT = "commander"


def format_rule(d):
    if d.get("kind") == "glossary":
        return f"[Glossary: {d['title']}] {d['text']}"
    title = f" ({d['title']})" if d.get("title") else ""
    ex = "".join(f"\n  Example: {e}" for e in d.get("examples", []))
    return f"[{d['rule_id']}]{title} {d['text']}{ex}"


def format_card(c, max_rulings=4):
    lines = [f"[[{c['name']}]] {c.get('mana_cost', '')} — {c.get('type_line', '')}", c.get("oracle_text", "")]
    lines += [f"  Ruling {r}" for r in c.get("rulings", [])[:max_rulings]]
    return "\n".join(lines)


def build_context(result, deck_report=None):
    parts = []
    if deck_report:
        parts.append("## Deck check\n" + deck_report.render())
    if result["rules"]:
        parts.append("## Comprehensive Rules\n" + "\n\n".join(format_rule(d) for d in result["rules"]))
    if result["cards"]:
        parts.append("## Cards\n" + "\n\n".join(format_card(c) for c in result["cards"]))
    return "\n\n".join(parts)


def resolve_card_mentions(retriever, question, ask_fn=input):
    """For every [[Card Name]] mention in the question, check whether that name is ambiguous
    (matches more than one card - e.g. several different planeswalkers all 'called' Narset).
    If so, print the candidates right here in the chat and use ask_fn to get the user's choice,
    then rewrite the mention to that card's exact full name before retrieval ever runs.
    Unambiguous mentions (the common case) pass through untouched, with no prompt at all.

    ask_fn defaults to the builtin input(); tests inject a fake one instead of monkeypatching
    builtins, same spirit as deck.check_deck's injected lookup callback."""
    for name in dict.fromkeys(hints.CARD_RE.findall(question)):  # dedupe, preserve first-seen order
        candidates = retriever.lookup_card_candidates(name)
        if len(candidates) <= 1:
            continue
        print(f"\n'{name}' could mean more than one card:")
        for i, c in enumerate(candidates, 1):
            print(f"  {i}) {c['name']} - {c.get('type_line', '')}")
        choice = ask_fn(f"Which did you mean? [1-{len(candidates)}, default 1]: ").strip()
        try:
            chosen = candidates[int(choice) - 1]
        except (ValueError, IndexError):
            chosen = candidates[0]  # unrecognized input - fall back to the top-ranked candidate
        question = question.replace(f"[[{name}]]", f"[[{chosen['name']}]]")
    return question


def answer(retriever, question, deck_text=None, fmt=None):
    question = resolve_card_mentions(retriever, question)
    result = retriever.retrieve(question)
    fmt = fmt or result["hints"].format or DEFAULT_FORMAT
    result["hints"].format = fmt
    report = check_deck(parse_decklist(deck_text), fmt, retriever.lookup_card) if deck_text else None
    context = build_context(result, report)

    h = result["hints"]
    purpose, scores = route.classify(question, h)
    if purpose in route.NO_MODEL_ROUTES:
        status = "answered directly from retrieval, no model needed"
    else:
        run_id = registry.latest_run(kind="gen-sft", purpose=purpose)
        status = f"using trained run {run_id}" if run_id else "no trained model yet for this purpose"
    print(f"\n[hints] rules={h.rule_ids} sections={h.sections} terms={h.terms} "
          f"cards={h.card_names} format={h.format}")
    print(f"[route] purpose={purpose} scores={scores} ({status})")
    print("[retrieved] " + ", ".join(d.get("rule_id") or d["title"] for d in result["rules"]))
    if result["cards"]:
        print("[cards] " + ", ".join(c["name"] for c in result["cards"]))
    print("\n" + context)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--deck", help="path to a decklist .txt")
    ap.add_argument("--format", help=f"defaults to {DEFAULT_FORMAT} (the only format supported for now)")
    return ap


def run(args):
    deck_text = Path(args.deck).read_text(encoding="utf-8") if args.deck else None
    r = Retriever()
    kw = dict(deck_text=deck_text, fmt=args.format)
    if args.question:
        answer(r, " ".join(args.question), **kw)
        return
    print("MTG rules assistant. Tag cards as [[Name]], cite rules like 702.19. Ctrl-D to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            break
        if q:
            answer(r, q, **kw)


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
