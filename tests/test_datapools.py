"""Tests for datapools.py's JSONL-backed pools (card_masking/reasoning_cot/deck_synergy) - no
Elasticsearch needed. The ES-backed card_generation_sft pool stays untested here, same as every
other ES-scan-backed function in this project (e.g. iter_sft_examples)."""
import json

from mtg_rag import datapools


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_jsonl_pool_count_page_and_sample(tmp_path):
    path = tmp_path / "card_masking.jsonl"
    rows = [{"prompt": f"p{i}", "completion": f"c{i}"} for i in range(10)]
    _write_jsonl(path, rows)

    pool = datapools._jsonl_pool("card_masking", "Card masking", "card_generation", path)
    assert pool.count() == 10
    assert pool.page(0, 3) == rows[:3]
    assert pool.page(8, 5) == rows[8:10]

    sampled = pool.sample(4, seed=0)
    assert len(sampled) == 4
    assert all(r in rows for r in sampled)
    # deterministic given the same seed
    assert pool.sample(4, seed=0) == sampled


def test_jsonl_pool_empty_when_file_missing(tmp_path):
    pool = datapools._jsonl_pool("reasoning_cot", "Reasoning CoT", "game_state", tmp_path / "missing.jsonl")
    assert pool.count() == 0
    assert pool.page(0, 10) == []
    assert pool.sample(10) == []


def test_list_pools_skips_pools_with_no_data(tmp_path, monkeypatch):
    # list_pools must skip an empty pool without erroring - monkeypatch _build_pools to a
    # JSONL-only set so this test needs no Elasticsearch at all.
    deck_path = tmp_path / "deck_synergy.jsonl"
    _write_jsonl(deck_path, [{"commander": "Atraxa", "candidate_card": "Sol Ring"}])

    def _stub_build_pools():
        return {
            "card_masking": datapools._jsonl_pool("card_masking", "Card masking", "card_generation", tmp_path / "card_masking.jsonl"),
            "deck_synergy": datapools._jsonl_pool("deck_synergy", "Deck synergy", "deck_building", deck_path),
        }

    monkeypatch.setattr(datapools, "_build_pools", _stub_build_pools)
    pools = datapools.list_pools()
    assert [p["id"] for p in pools] == ["deck_synergy"]
    assert pools[0]["count"] == 1


def test_get_pool_rejects_unknown_id():
    try:
        datapools.get_pool("not-a-real-pool")
        assert False, "expected ValueError"
    except ValueError:
        pass
