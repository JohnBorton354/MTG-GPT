from mtg_rag import registry


def test_save_and_list_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    run_id = registry.new_run_id("gen-sft")

    throwaway_checkpoint = tmp_path / "throwaway_checkpoint.bin"
    throwaway_checkpoint.write_bytes(b"not a real model, just bytes standing in for one")

    registry.save_run(
        run_id,
        meta={"kind": "gen-sft", "purpose": "game_state", "status": "completed"},
        arch={"n_layer": 4, "n_head": 4, "n_embd": 128},
        train={"lr": 3e-4},
        checkpoint_path=throwaway_checkpoint,
    )
    registry.append_metric(run_id, {"step": 1, "loss": 4.2})
    registry.append_metric(run_id, {"step": 2, "loss": 3.9})

    loaded = registry.load_run(run_id)
    assert loaded["meta"]["purpose"] == "game_state"
    assert loaded["arch"]["n_embd"] == 128
    assert loaded["train"]["lr"] == 3e-4
    assert loaded["checkpoint_path"].read_bytes() == b"not a real model, just bytes standing in for one"

    runs = registry.list_runs(kind="gen-sft", purpose="game_state")
    assert [r["run_id"] for r in runs] == [run_id]
    assert registry.latest_run(kind="gen-sft", purpose="game_state") == run_id
    assert registry.latest_run(kind="gen-sft", purpose="deck_building") is None


def test_load_run_missing_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    assert registry.load_run("gen-sft-does-not-exist") is None


def test_new_run_id_rejects_unknown_kind():
    try:
        registry.new_run_id("not-a-real-kind")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_list_runs_empty_when_runs_dir_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path / "does-not-exist-yet")
    assert registry.list_runs() == []
    assert registry.latest_run() is None
