"""Card naming, decoupled from card_generation's feature/text model (see train_sft.py's
module docstring and PLAN.md). The model that learns attributes -> oracle text never predicts
the name - this module supplies it separately, via a plain character-level Markov chain built
from the real names already in mtg-cards, bucketed by primary type and theme (the card's own
most notable keyword). No training loop, no GPU: naming is a much smaller problem than
generating coherent card text, and a frequency table gets a reasonable result without either.

    python -m mtg_rag namegen --build          # (re)build data/generated/namegen_tables.json
    python -m mtg_rag namegen --type Creature --keywords Flying --dry-run
"""
import json
import random
from collections import Counter, defaultdict

from elasticsearch import helpers

from .config import CARDS_INDEX, DATA_DIR
from .es import client

GENERATED_DIR = DATA_DIR / "generated"
TABLES_PATH = GENERATED_DIR / "namegen_tables.json"

ORDER = 3  # how many preceding characters predict the next one
START, END = "\x01", "\x02"  # sentinels: pad every name so the chain can start/stop itself
MIN_BUCKET_NAMES = 25  # below this, fall back to the type-only bucket, then the global one

# Priority order matters: a type_line like "Artifact Creature" should bucket as Creature, not
# Artifact - creatures dominate naming conventions far more distinctively than the supertype.
PRIMARY_TYPES = ["Planeswalker", "Creature", "Battle", "Land", "Artifact", "Enchantment", "Instant", "Sorcery"]

# Not exhaustive, not a content-moderation system - just a cheap substring check so an unlucky
# Markov-chain stitch doesn't surface something obviously bad. Checked against the lowercased
# generated name.
_BLOCKLIST = {"fuck", "shit", "nigger", "faggot", "cunt", "retard"}


def _primary_type(type_line):
    for t in PRIMARY_TYPES:
        if t in (type_line or ""):
            return t
    return "Other"


def _theme_of(keywords):
    """The bucketing key's theme component: the alphabetically-first keyword, or '_none'.
    Used identically at build time (from a card's own keyword list) and at generate time (from
    the caller's requested keywords) so the two sides bucket the same way by construction."""
    return sorted(keywords)[0] if keywords else "_none"


def _bucket_key(type_line, keywords):
    return f"{_primary_type(type_line)}::{_theme_of(keywords)}"


def _type_only_key(type_line):
    return f"{_primary_type(type_line)}::_none"


def _pad(name):
    return [START] * ORDER + list(name) + [END]


def _add_to_chain(chain, name):
    padded = _pad(name)
    for i in range(len(padded) - ORDER):
        context = "".join(padded[i:i + ORDER])
        chain.setdefault(context, Counter())[padded[i + ORDER]] += 1


def _iter_name_rows(es):
    """Yields (name, type_line, keywords) for every named card - same scan pattern
    train_sft.iter_sft_examples/train.iter_card_texts already use."""
    fields = ["name", "type_line", "keywords"]
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=fields):
        src = hit["_source"]
        name = src.get("name", "")
        if name:
            yield name, src.get("type_line", "") or "", src.get("keywords", []) or []


def build_tables(es=None, refresh=False):
    """Builds (or loads the cached) per-bucket Markov chains. Returns the cache dict:
    {"buckets": {key: {"chain": {...}, "count": N}}, "global": {"chain": {...}, "count": N},
    "all_names": [...]} - "all_names" backs generate_name's verbatim-regurgitation check.

    Buckets with fewer than MIN_BUCKET_NAMES cards still get a chain (cheap to keep), but
    generate_name only uses one directly if it clears that threshold - see its fallback
    hierarchy. Cached to TABLES_PATH; pass refresh=True to rebuild from Elasticsearch instead
    of trusting a possibly-stale cache (mirrors ingest_symbology.py's --refresh convention)."""
    if TABLES_PATH.exists() and not refresh:
        return json.loads(TABLES_PATH.read_text(encoding="utf-8"))

    es = es or client()
    bucket_chains = defaultdict(dict)
    bucket_counts = Counter()
    global_chain = {}
    all_names = []

    for name, type_line, keywords in _iter_name_rows(es):
        all_names.append(name)
        key = _bucket_key(type_line, keywords)
        _add_to_chain(bucket_chains[key], name)
        bucket_counts[key] += 1
        _add_to_chain(global_chain, name)

    cache = {
        "buckets": {
            key: {"chain": {ctx: dict(counts) for ctx, counts in chain.items()}, "count": bucket_counts[key]}
            for key, chain in bucket_chains.items()
        },
        "global": {"chain": {ctx: dict(counts) for ctx, counts in global_chain.items()}, "count": len(all_names)},
        "all_names": all_names,
    }
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_PATH.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _sample_from_chain(chain, rng, max_len):
    context = START * ORDER
    out = []
    for _ in range(max_len):
        counts = chain.get(context)
        if not counts:
            break
        chars, weights = zip(*counts.items())
        nxt = rng.choices(chars, weights=weights, k=1)[0]
        if nxt == END:
            break
        out.append(nxt)
        context = (context + nxt)[-ORDER:]
    return "".join(out)


def _fails_blocklist(name):
    lowered = name.lower()
    return any(bad in lowered for bad in _BLOCKLIST)


def generate_name(type_line, keywords=(), colors=(), rng=None, max_len=40, max_tries=10, cache=None):
    """Samples a name for the given (type_line, keywords) - colors is accepted for symmetry
    with the rest of card_generation's attribute set but doesn't affect bucketing; Magic's
    naming conventions track type/theme far more than color. Falls back from the exact
    type+theme bucket to the type-only bucket to the global chain, in that order, whichever is
    the first to both exist and clear MIN_BUCKET_NAMES (the global chain is exempt from the
    threshold - it's the backstop by definition). Retries on an exact match against a real
    existing name or a blocklist hit; if max_tries is exhausted, returns the longest attempt
    seen rather than erroring, since a merely-generic name is a fine degraded result."""
    cache = cache or build_tables()
    rng = rng or random.Random()

    for key in (_bucket_key(type_line, keywords), _type_only_key(type_line)):
        bucket = cache["buckets"].get(key)
        if bucket and bucket["count"] >= MIN_BUCKET_NAMES:
            chain = bucket["chain"]
            break
    else:
        chain = cache["global"]["chain"]

    names = set(cache.get("all_names", []))
    best = ""
    for _ in range(max_tries):
        candidate = _sample_from_chain(chain, rng, max_len).strip()
        if candidate and candidate not in names and not _fails_blocklist(candidate):
            return candidate
        if len(candidate) > len(best):
            best = candidate
    return best or "(unnamed)"
