"""Training-pool introspection: every named pool of training examples - the from-scratch
card_generation SFT set today, and once datagen/'s scripts have been run, their JSONL outputs
too - exposed through one uniform count/sample/page API. This is what lets the frontend's Data
tab show either a random subset or the complete (paginated) set of what a model actually trains
on, not just loss curves after the fact.

No torch import here (mirrors registry.py's own boundary) - this module only reads already-
materialized examples, it never builds or loads a model. A pool whose backing data doesn't
exist yet (e.g. a datagen script that hasn't been run) simply doesn't show up in list_pools,
rather than appearing as a permanently-empty, confusing entry.
"""
import json
import random
from dataclasses import dataclass
from typing import Callable, Optional

from . import train_sft
from .config import CARDS_INDEX, DATA_DIR
from .es import client

GENERATED_DIR = DATA_DIR / "generated"


@dataclass
class Pool:
    id: str
    label: str
    purpose: str
    count: Callable[[], int]
    sample: Callable[[int, Optional[int]], list[dict]]
    page: Callable[[int, int], list[dict]]


def _es_card_pool(pool_id, label, purpose, query, row_mapper):
    def count():
        return client().count(index=CARDS_INDEX, query=query)["count"]

    def page(offset, limit):
        hits = client().search(index=CARDS_INDEX, query=query, from_=offset, size=limit)["hits"]["hits"]
        return [row_mapper(h["_source"]) for h in hits]

    def sample(n, seed=None):
        scored = {
            "function_score": {
                "query": query,
                # random_score needs an explicit doc-values field to hash against for a
                # reproducible-per-seed ordering; without one, recent ES versions fall back to
                # _id, which requires fielddata (disabled by default) and 400s. _seq_no is
                # always present and already doc-valued, so it costs nothing extra to use here.
                "random_score": {"seed": seed if seed is not None else random.randint(0, 2**31 - 1), "field": "_seq_no"},
            }
        }
        hits = client().search(index=CARDS_INDEX, query=scored, size=n)["hits"]["hits"]
        return [row_mapper(h["_source"]) for h in hits]

    return Pool(id=pool_id, label=label, purpose=purpose, count=count, sample=sample, page=page)


def _jsonl_pool(pool_id, label, purpose, path):
    def _lines():
        if not path.exists():
            return []
        return path.read_text(encoding="utf-8").splitlines()

    def count():
        return len(_lines())

    def page(offset, limit):
        return [json.loads(line) for line in _lines()[offset:offset + limit]]

    def sample(n, seed=None):
        lines = _lines()
        rng = random.Random(seed)
        return [json.loads(line) for line in rng.sample(lines, min(n, len(lines)))]

    return Pool(id=pool_id, label=label, purpose=purpose, count=count, sample=sample, page=page)


_CARD_GEN_QUERY = {"bool": {"must": [{"exists": {"field": "name"}}, {"exists": {"field": "oracle_text"}}]}}


def _card_gen_row(src):
    name, oracle_text = src.get("name", ""), src.get("oracle_text", "")
    prompt = train_sft._card_prompt(src.get("mana_cost", ""), src.get("type_line", ""), src.get("colors", []), src.get("keywords", []))
    completion = train_sft._card_completion(name, oracle_text)
    return {"prompt": prompt, "completion": completion}


# datagen/*.py scripts write their output here under these exact names (see each script's
# module docstring) - this is the shared contract between Part B's generators and the viewer.
_JSONL_POOLS = [
    ("card_masking", "Card generation (masked variants)", "card_generation", "card_masking.jsonl"),
    ("reasoning_cot", "Game state reasoning (chain of thought)", "game_state", "reasoning_cot.jsonl"),
    ("deck_synergy", "Deck building (synergy)", "deck_building", "deck_synergy.jsonl"),
]


def _build_pools():
    pools = {
        "card_generation_sft": _es_card_pool(
            "card_generation_sft", "Card generation (SFT)", "card_generation", _CARD_GEN_QUERY, _card_gen_row,
        ),
    }
    for pool_id, label, purpose, fname in _JSONL_POOLS:
        pools[pool_id] = _jsonl_pool(pool_id, label, purpose, GENERATED_DIR / fname)
    return pools


def list_pools():
    """Metadata for every pool that currently has at least one example available."""
    out = []
    for pool in _build_pools().values():
        n = pool.count()
        if n == 0:
            continue
        out.append({"id": pool.id, "label": pool.label, "purpose": pool.purpose, "count": n})
    return out


def get_pool(pool_id):
    pool = _build_pools().get(pool_id)
    if pool is None:
        raise ValueError(f"unknown pool {pool_id!r}")
    return pool
