"""CPU-only, offline (no ES): confirms train.train()'s new pause/resume mechanics -
should_pause saving a resumable snapshot and stopping cleanly, periodic checkpoint_every saves
with keep_last pruning, and a genuine pause -> resume -> continue cycle picking up training
from exactly the right step. Mirrors test_train_metrics.py's _tiny_setup/no-ES style."""
import pytest

torch = pytest.importorskip("torch")

from mtg_rag import registry, train
from mtg_rag.models.gpt import GPT, GPTConfig
from mtg_rag.tokenizer import CharTokenizer


def _tiny_setup():
    text = "abcdefghijklmnopqrstuvwxyz " * 50
    tokenizer = CharTokenizer.from_text(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(ids))
    train_ids, val_ids = ids[:split], ids[split:]
    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=16, n_embd=8,
        layers=[{"kind": "attention", "n_head": 2}, {"kind": "mlp", "hidden_mult": 2}],
    )
    model = GPT(cfg)
    return model, train_ids, val_ids, tokenizer


def test_should_pause_saves_a_resumable_snapshot_and_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    model, train_ids, val_ids, _tok = _tiny_setup()
    run_id = "gen-pretrain-pause-test"
    tcfg = train.TrainConfig(batch_size=2, block_size=16, max_steps=10, eval_interval=100, device=torch.device("cpu"))

    # Pauses exactly at step 3 (the loop's should_pause check happens before that step runs).
    pause_at_step = 3
    calls = {"n": 0}

    def should_pause():
        calls["n"] += 1
        return calls["n"] > pause_at_step

    train.train(model, train_ids, val_ids, tcfg, run_id=run_id, should_pause=should_pause, checkpoint_every=0)

    steps = registry.list_resume_steps(run_id)
    assert steps == [pause_at_step]
    snapshot = train.load_resume_checkpoint(run_id, pause_at_step)
    assert snapshot["step"] == pause_at_step
    assert "optimizer_state_dict" in snapshot
    assert "scaler_state_dict" in snapshot
    assert "rng_state" in snapshot


def test_periodic_checkpointing_prunes_to_keep_last(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    model, train_ids, val_ids, _tok = _tiny_setup()
    run_id = "gen-pretrain-periodic-test"
    tcfg = train.TrainConfig(batch_size=2, block_size=16, max_steps=10, eval_interval=100, device=torch.device("cpu"))

    train.train(model, train_ids, val_ids, tcfg, run_id=run_id, checkpoint_every=2, keep_last_checkpoints=2)

    # Snapshots would land at steps 2,4,6,8,10 (five checkpoint_every=2 hits over 10 steps);
    # only the last 2 should survive pruning.
    assert registry.list_resume_steps(run_id) == [8, 10]


def test_pause_then_resume_continues_from_the_right_step(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    model, train_ids, val_ids, _tok = _tiny_setup()
    run_id = "gen-pretrain-resume-test"
    tcfg = train.TrainConfig(batch_size=2, block_size=16, max_steps=6, eval_interval=100, device=torch.device("cpu"))

    pause_at_step = 3
    calls = {"n": 0}

    def should_pause():
        calls["n"] += 1
        return calls["n"] > pause_at_step

    # lr_at_step is called exactly once per executed outer-loop step (unlike get_batch, which
    # is also called from evaluate()/capture_layer_stats()'s own eval_iters loops whenever the
    # last step happens to coincide with an eval - not a reliable step-count signal here).
    seen_steps = []
    orig_lr_at_step = train.lr_at_step

    def tracking_lr_at_step(step, **kwargs):
        seen_steps.append(step)
        return orig_lr_at_step(step, **kwargs)

    monkeypatch.setattr(train, "lr_at_step", tracking_lr_at_step)
    train.train(model, train_ids, val_ids, tcfg, run_id=run_id, should_pause=should_pause)
    assert seen_steps == [0, 1, 2]  # steps 0,1,2 ran; paused before step 3

    resume_step = registry.latest_resume_step(run_id)
    assert resume_step == pause_at_step
    snapshot = train.load_resume_checkpoint(run_id, resume_step)

    resumed_model, _rt, _rv, _rtok = _tiny_setup()
    resumed_model.load_state_dict(snapshot["model_state_dict"])
    opt = train.configure_optimizer(resumed_model, tcfg.weight_decay, tcfg.lr)
    opt.load_state_dict(snapshot["optimizer_state_dict"])
    scaler = torch.amp.GradScaler(tcfg.device.type, enabled=(tcfg.dtype == torch.float16))
    scaler.load_state_dict(snapshot["scaler_state_dict"])

    seen_steps.clear()
    train.train(
        resumed_model, train_ids, val_ids, tcfg, run_id=run_id, start_step=resume_step,
        opt=opt, scaler=scaler, checkpoint_every=0,
    )
    assert seen_steps == [3, 4, 5]  # continued from exactly where it paused, ran to completion
