"""Elasticsearch client and index mappings."""
from elasticsearch import Elasticsearch

from .config import EMBED_DIMS, ES_URL

SETTINGS = {
    "analysis": {
        "normalizer": {"lower": {"type": "custom", "filter": ["lowercase", "asciifolding"]}}
    }
}

VECTOR = {"type": "dense_vector", "dims": EMBED_DIMS, "index": True, "similarity": "cosine"}
RAW_LOWER = {"raw": {"type": "keyword", "normalizer": "lower"}}

# One document per rule/subrule, plus one per glossary entry (kind = rule | glossary).
RULES_MAPPING = {
    "properties": {
        "kind": {"type": "keyword"},
        "rule_id": {"type": "keyword"},        # e.g. 702.19b
        "parent_id": {"type": "keyword"},      # e.g. 702.19
        "section_id": {"type": "keyword"},     # e.g. 702
        "section": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
        "chapter": {"type": "keyword"},
        "title": {"type": "text", "analyzer": "english", "fields": RAW_LOWER},  # e.g. Trample
        "text": {"type": "text", "analyzer": "english"},
        "examples": {"type": "text", "analyzer": "english"},
        "see_rules": {"type": "keyword"},      # rule ids a glossary entry points to
        "effective_date": {"type": "keyword"},
        "vector": VECTOR,
    }
}

# One document per Oracle card (Scryfall oracle_cards bulk file).
CARDS_MAPPING = {
    "properties": {
        "oracle_id": {"type": "keyword"},
        "name": {"type": "text", "fields": RAW_LOWER},
        "front_name": {"type": "keyword", "normalizer": "lower"},
        "short_name": {"type": "keyword", "normalizer": "lower"},
        "mana_cost": {"type": "keyword"},
        "cmc": {"type": "float"},
        "type_line": {"type": "text"},
        "oracle_text": {"type": "text", "analyzer": "english"},
        "keywords": {"type": "keyword", "normalizer": "lower"},
        "colors": {"type": "keyword"},
        "color_identity": {"type": "keyword"},
        "legal_formats": {"type": "keyword"},
        "restricted_formats": {"type": "keyword"},
        "banned_formats": {"type": "keyword"},
        "rulings": {"type": "text", "analyzer": "english"},
        "scryfall_uri": {"type": "keyword", "index": False},
        # Derived from type_line (see ingest_cards._type_parts) and Scryfall's own
        # set/rarity/released_at fields - all for faceted browsing in the Data tab's Cards
        # sub-tab, not used by retrieve.py's search. oracle_cards bulk data gives one
        # representative printing per card, so set/rarity reflect only that printing.
        "card_supertypes": {"type": "keyword"},
        "card_types": {"type": "keyword"},
        "card_subtypes": {"type": "keyword"},
        "set": {"type": "keyword"},
        "set_name": {"type": "keyword"},
        "rarity": {"type": "keyword"},
        "released_at": {"type": "keyword"},
        # Hotlinked to Scryfall's CDN, never downloaded/hosted ourselves - index: False since
        # these are opaque reference URLs, not something to search on (same treatment as
        # scryfall_uri above).
        "image_small": {"type": "keyword", "index": False},
        "image_normal": {"type": "keyword", "index": False},
        "vector": VECTOR,
    }
}


def client():
    return Elasticsearch(ES_URL, request_timeout=60)


def create_index(es, name, mappings, recreate=False):
    if es.indices.exists(index=name):
        if not recreate:
            return
        es.indices.delete(index=name)
    es.indices.create(index=name, settings=SETTINGS, mappings=mappings)
