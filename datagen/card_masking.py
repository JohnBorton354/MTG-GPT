"""card_generation training data: masked-attribute reconstruction. A card with some attributes
genuinely missing, paired with the model's actual job: fill in only the missing ones - never
the name (see mtg_rag/namegen.py and mtg_rag/train_sft.py's module docstrings for why), and
never a flat full-sequence loss over the whole card.

This is the user's originally-proposed strategy ("mask attributes, use the full card to compute
loss"), revised per the issues that strategy raises and how each is resolved here:

1. **Loss dilution / misleading metrics.** If the given (unmasked) fields also sit inside the
   loss target, most of that loss is near-zero - predicting tokens already present in the input
   isn't a skill, it's copying. Fix: `missing_spans` records exactly which character ranges of
   `completion` correspond to the genuinely-missing fields; mtg_rag.train_sft._encode_masked_
   example masks the loss (-100) everywhere else in the completion too, not just the prompt -
   loss only ever lands on what was actually unknown. (CharTokenizer is character-level, so a
   character offset *is* a token offset - no alignment step needed.)
2. **Name-based shortcut/memorization - resolved by architecture, not mitigation.** `name` is
   never a candidate field (see FIELDS below): it never appears in `prompt` or `completion` at
   all. The remaining fingerprint risk - a sufficiently distinctive mana_cost+type_line+keywords
   combination can still identify one specific real card even with the name gone - is why
   `--holdout-frac` exists: a slice of cards is excluded from *all* variant generation, reserved
   purely to measure generalization vs. memorization later, never trained on in any form.
3. **Missing-field sentinel.** The literal string "{missing}" - chosen because it can't collide
   with real oracle text (unlike a blank or ellipsis), consistent with this project's existing
   bracket convention for synthetic markers (cardnames.py's "{self}").
4. **Masking-pattern realism.** MASK_COUNT_WEIGHTS below weights toward one-or-two-fields
   missing, not uniformly across the whole field pool - "finish my card given its cost/type" is
   the realistic product case; "reconstruct almost everything from one given field" is a rarer,
   harder, quiz-like task that shouldn't dominate the training distribution.
5. **Train/val leakage once multiple variants exist per card.** Cards are split into
   trainable/holdout *before* any variant is generated (see build_dataset) - splitting by row
   afterward would let near-duplicate variants of the same card land on both sides of a split,
   inflating validation scores.

Output: one JSON object per line - {"prompt", "completion", "missing_fields", "missing_spans",
"oracle_id"} - at data/generated/card_masking.jsonl, registered as a pool mtg_rag/datapools.py
already knows how to list/sample/page (see that module's _JSONL_POOLS). Plugs into
train_sft.py's existing pipeline via run_sft(..., masked_jsonl_path=...) - no training-loop
changes needed, only the example-construction step differs from iter_sft_examples.

    python -m datagen.card_masking --dry-run --limit 20
    python -m datagen.card_masking --variants-per-card 3 --holdout-frac 0.05
"""
import argparse
import json
import random

from elasticsearch import helpers

from mtg_rag import cardnames
from mtg_rag.config import CARDS_INDEX, DATA_DIR
from mtg_rag.es import client

OUTPUT_PATH = DATA_DIR / "generated" / "card_masking.jsonl"
HOLDOUT_PATH = DATA_DIR / "generated" / "card_masking_holdout_ids.json"
MISSING = "{missing}"

# Deliberately excludes "name" - see module docstring, issue 2. Also excludes any field not
# already part of card_generation's established prompt/completion shape (train_sft.py's
# _card_prompt/_card_completion) - power/toughness/loyalty aren't even ingested into
# mtg-cards (see es.py's CARDS_MAPPING), so they can't be masked here either.
FIELDS = ["mana_cost", "type_line", "colors", "keywords", "oracle_text"]
FIELD_LABELS = {
    "mana_cost": "Mana cost", "type_line": "Type", "colors": "Colors",
    "keywords": "Keywords", "oracle_text": "Oracle text",
}
MASK_COUNT_WEIGHTS = {1: 0.55, 2: 0.3, 3: 0.1, 4: 0.05}


def _render_value(field, value):
    return ", ".join(value) if field in ("colors", "keywords") else str(value)


def _present_fields(card):
    """Fields this card actually has a non-empty value for, in FIELDS order - a card simply
    doesn't mention a field it lacks (e.g. a land's missing Colors line) rather than rendering
    a fallback placeholder for it; only fields genuinely present are ever masking candidates."""
    return [f for f in FIELDS if card.get(f) not in (None, "", [])]


def _build_variant(card, rng):
    """One masked-variant example for `card`, or None if it has too few present fields to mask
    meaningfully (at least one field must stay as context)."""
    present = _present_fields(card)
    if len(present) < 2:
        return None

    max_mask = min(len(present) - 1, max(MASK_COUNT_WEIGHTS))
    counts = [c for c in MASK_COUNT_WEIGHTS if c <= max_mask]
    n = rng.choices(counts, weights=[MASK_COUNT_WEIGHTS[c] for c in counts])[0]
    missing_fields = sorted(rng.sample(present, n), key=FIELDS.index)

    name = card.get("name", "")

    def render(reveal_missing):
        lines, spans = [], {}
        for field in present:
            prefix = f"{FIELD_LABELS[field]}: "
            if field in missing_fields and not reveal_missing:
                value_text = MISSING
            else:
                value_text = _render_value(field, card[field])
                if field == "oracle_text":
                    value_text = cardnames.anonymize_self_references(name, value_text)
            start = sum(len(l) + 1 for l in lines) + len(prefix)
            lines.append(prefix + value_text)
            if field in missing_fields:
                spans[field] = (start, start + len(value_text))
        return "\n".join(lines), spans

    masked_body, _ = render(reveal_missing=False)
    prompt = "Generate a Magic: The Gathering card.\n" + masked_body + "\n\nCard:\n"
    completion, spans = render(reveal_missing=True)

    return {
        "prompt": prompt,
        "completion": completion,
        "missing_fields": missing_fields,
        "missing_spans": [list(spans[f]) for f in missing_fields],
        "oracle_id": card["oracle_id"],
    }


def iter_cards(es):
    fields = ["oracle_id", "name", *FIELDS]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        yield hit["_source"]


def build_dataset(variants_per_card=2, holdout_frac=0.05, seed=0, limit=None, es=None):
    """Returns (rows, holdout_oracle_ids). See module docstring issue 5 for why the
    trainable/holdout split happens before any variant is generated, not after."""
    es = es or client()
    cards = list(iter_cards(es))
    rng = random.Random(seed)
    rng.shuffle(cards)
    if limit:
        cards = cards[:limit]

    split = int((1 - holdout_frac) * len(cards))
    trainable, holdout = cards[:split], cards[split:]

    rows = []
    for card in trainable:
        for _ in range(variants_per_card):
            row = _build_variant(card, rng)
            if row:
                rows.append(row)
    return rows, [c["oracle_id"] for c in holdout]


def run(args):
    rows, holdout_ids = build_dataset(
        variants_per_card=args.variants_per_card, holdout_frac=args.holdout_frac,
        seed=args.seed, limit=args.limit,
    )
    if args.dry_run:
        for row in rows[:5]:
            print(json.dumps(row, indent=2))
        print(f"\n{len(rows)} examples would be written, {len(holdout_ids)} cards held out entirely.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    HOLDOUT_PATH.write_text(json.dumps(holdout_ids), encoding="utf-8")
    print(f"{len(rows)} examples -> {OUTPUT_PATH}")
    print(f"{len(holdout_ids)} held-out card ids (never trained on) -> {HOLDOUT_PATH}")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants-per-card", type=int, default=2)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="cap the number of cards scanned (testing)")
    ap.add_argument("--dry-run", action="store_true", help="print a handful of examples, write nothing")
    return ap


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
