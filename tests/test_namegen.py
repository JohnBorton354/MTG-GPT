"""Pure-function tests for namegen.py - no Elasticsearch, build_tables itself stays untested
(same reasoning the other iter_*_examples/scan-backed functions get, e.g. test_train_sft.py)."""
import random

from mtg_rag.namegen import (
    _add_to_chain,
    _bucket_key,
    _fails_blocklist,
    _primary_type,
    _sample_from_chain,
    _theme_of,
    _type_only_key,
    generate_name,
)

_ABOVE_THRESHOLD = 9999  # any count >= MIN_BUCKET_NAMES, so a bucket is used directly


def test_primary_type_picks_creature_over_artifact():
    assert _primary_type("Artifact Creature — Golem") == "Creature"


def test_primary_type_falls_back_to_other():
    assert _primary_type("Conspiracy") == "Other"


def test_theme_of_picks_alphabetically_first_keyword():
    assert _theme_of(["Trample", "Flying", "Haste"]) == "Flying"


def test_theme_of_none_when_no_keywords():
    assert _theme_of([]) == "_none"


def test_bucket_key_matches_type_only_key_when_untyped():
    assert _bucket_key("Land", []) == _type_only_key("Land")


def test_chain_regenerates_a_trained_name_given_enough_tries():
    chain = {}
    _add_to_chain(chain, "Sol Ring")
    out = _sample_from_chain(chain, random.Random(0), max_len=40)
    # a chain trained on exactly one name has nowhere else to go at every context
    assert out == "Sol Ring"


def test_fails_blocklist_catches_bad_substring():
    assert _fails_blocklist("some Shit name")
    assert not _fails_blocklist("Sol Ring")


def test_generate_name_falls_back_to_global_chain_for_unknown_bucket():
    cache = {
        "buckets": {},
        "global": {"chain": {}, "count": 0},
        "all_names": [],
    }
    _add_to_chain(cache["global"]["chain"], "Lightning Bolt")
    name = generate_name("Instant", keywords=[], cache=cache, rng=random.Random(1))
    assert name == "Lightning Bolt"


def test_generate_name_retries_past_a_verbatim_match():
    chain = {}
    _add_to_chain(chain, "Sol Ring")
    cache = {
        "buckets": {"Artifact::_none": {"chain": chain, "count": _ABOVE_THRESHOLD}},
        "global": {"chain": {}, "count": 0},
        "all_names": ["Sol Ring"],
    }
    name = generate_name("Artifact", keywords=[], cache=cache, rng=random.Random(2), max_tries=3)
    # every retry regenerates the same chain-forced "Sol Ring" - max_tries exhausted, falls
    # back to the best (only) attempt seen rather than erroring
    assert name == "Sol Ring"
