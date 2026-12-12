"""Index card Oracle text + official rulings from Scryfall bulk data.

    python -m mtg_rag.ingest_cards --recreate            # with vectors (slow on CPU)
    python -m mtg_rag.ingest_cards --recreate --no-vectors

Scryfall updates bulk files every 12 hours; re-run with --refresh after set releases.
"""
import argparse
import gzip
import json
from collections import defaultdict

import requests
from elasticsearch import helpers

from . import cardnames
from .config import CARDS_INDEX, DATA_DIR, USER_AGENT
from .es import CARDS_MAPPING, client, create_index

HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
SKIP_LAYOUTS = {"art_series", "token", "double_faced_token", "emblem", "vanguard", "scheme", "planar"}


def download(kind, refresh=False):
    """kind: 'oracle_cards' or 'rulings'. Scryfall serves bulk data as gzipped JSON Lines."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{kind}.jsonl.gz"
    if path.exists() and not refresh:
        return path
    index = requests.get("https://api.scryfall.com/bulk-data", headers=HEADERS, timeout=30).json()
    uri = next(d["jsonl_download_uri"] for d in index["data"] if d["type"] == kind)
    print(f"Downloading {kind} ...")
    with requests.get(uri, headers=HEADERS, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path


def load_bulk_jsonl(path):
    """Yield one parsed JSON object per line from a gzipped JSON-Lines bulk file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _faces(card, field):
    if card.get(field):
        return card[field]
    return " // ".join(f.get(field, "") for f in card.get("card_faces", []) if f.get(field))


def to_doc(card, rulings):
    legal = card.get("legalities", {})
    oracle = card.get("oracle_text")
    if oracle is None:  # split / transform / MDFC cards keep text per face
        oracle = "\n//\n".join(
            f"{f.get('name')}: {f.get('type_line', '')}\n{f.get('oracle_text', '')}"
            for f in card.get("card_faces", [])
        )
    return {
        "oracle_id": card.get("oracle_id"),
        "name": card["name"],
        "front_name": card["name"].split(" // ")[0],
        "short_name": cardnames.name_variants(card["name"])[-1],
        "mana_cost": _faces(card, "mana_cost"),
        "cmc": card.get("cmc"),
        "type_line": _faces(card, "type_line"),
        "oracle_text": oracle,
        "keywords": card.get("keywords", []),
        "colors": card.get("colors") or sorted({c for f in card.get("card_faces", []) for c in f.get("colors", [])}),
        "color_identity": card.get("color_identity", []),
        "legal_formats": [f for f, s in legal.items() if s == "legal"],
        "restricted_formats": [f for f, s in legal.items() if s == "restricted"],
        "banned_formats": [f for f, s in legal.items() if s == "banned"],
        "rulings": rulings.get(card.get("oracle_id"), []),
        "scryfall_uri": card.get("scryfall_uri"),
    }


def card_embedding_text(d):
    return f"{d['name']} {d['mana_cost']} — {d['type_line']}\n{d['oracle_text']}"


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download bulk files")
    ap.add_argument("--no-vectors", action="store_true", help="keyword search only (much faster)")
    return ap


def run(args):
    cards = list(load_bulk_jsonl(download("oracle_cards", args.refresh)))
    rulings = defaultdict(list)
    for r in load_bulk_jsonl(download("rulings", args.refresh)):
        rulings[r["oracle_id"]].append(f"({r['published_at']}) {r['comment']}")

    docs = [to_doc(c, rulings) for c in cards if c.get("layout") not in SKIP_LAYOUTS]
    print(f"{len(docs)} cards to index")

    if not args.no_vectors:
        from .embed import embed_docs

        for d, v in zip(docs, embed_docs([card_embedding_text(d) for d in docs])):
            d["vector"] = v

    es = client()
    create_index(es, CARDS_INDEX, CARDS_MAPPING, recreate=args.recreate)
    actions = ({"_index": CARDS_INDEX, "_id": d["oracle_id"], "_source": d} for d in docs)
    ok, errors = helpers.bulk(es, actions, raise_on_error=False, chunk_size=1000)
    es.indices.refresh(index=CARDS_INDEX)
    print(f"Indexed {ok} cards into '{CARDS_INDEX}'" + (f", {len(errors)} errors" if errors else ""))


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
