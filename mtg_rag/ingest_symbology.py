"""Downloads Magic's mana/tap/loyalty symbol list from Scryfall's /symbology endpoint and
caches it to data/symbology.json - the canonical custom-token list lora_base.py adds to a
public base model's tokenizer (see PLAN.md Phase 2.5 / CLAUDE.md). Mirrors ingest_cards.py's
download-and-cache pattern, but this hits a small plain-JSON endpoint (~180 symbols: {W}, {2/U},
{T}, {Q}, {+1}, Phyrexian/hybrid combos, ...), not Scryfall's gzipped bulk-data pipeline - there's
no Elasticsearch index involved at all.

    python -m mtg_rag symbology            # downloads once, cached thereafter
    python -m mtg_rag symbology --refresh  # re-downloads even if a cached copy exists
"""
import json

import requests

from .config import DATA_DIR, SYMBOLOGY_PATH, USER_AGENT

HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
SYMBOLOGY_URL = "https://api.scryfall.com/symbology"


def download(refresh=False):
    """Returns the raw list of symbol objects Scryfall serves (each has at least a "symbol"
    field, plus "english"/"represents_mana"/etc. metadata this project doesn't otherwise use).
    Cached at SYMBOLOGY_PATH; pass refresh=True to re-fetch even if a cached copy exists -
    Scryfall occasionally adds symbols on new-set releases, same reasoning ingest_cards.py's
    --refresh has."""
    if SYMBOLOGY_PATH.exists() and not refresh:
        return json.loads(SYMBOLOGY_PATH.read_text(encoding="utf-8"))
    resp = requests.get(SYMBOLOGY_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()["data"]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SYMBOLOGY_PATH.write_text(json.dumps(data), encoding="utf-8")
    return data


def symbol_strings(refresh=False):
    """Just the literal symbol strings (e.g. "{W}", "{2/U}") - what lora_base.
    extend_tokenizer_and_model actually adds as tokens. The rest of each symbol's metadata stays
    in the cached file for reference but isn't used for tokenization."""
    return [s["symbol"] for s in download(refresh=refresh) if s.get("symbol")]


def run(args):
    symbols = symbol_strings(refresh=args.refresh)
    print(f"{len(symbols)} symbols cached at {SYMBOLOGY_PATH}")


def build_parser_args(sub):
    """Registers the `symbology` subcommand on an existing argparse subparsers object - called
    from cli.py's build_parser, mirroring export_graph's own registration style."""
    p = sub.add_parser("symbology", help="download Scryfall's mana/tap/loyalty symbol list")
    p.add_argument("--refresh", action="store_true", help="re-download even if already cached")
    return p
