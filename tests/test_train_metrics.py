"""CPU-only, offline (no ES, no real corpus): confirms train.train() logs grad_norm, sample, and
layer_stats records correctly and train_service.py's readers reshape them into the frontend's
shape - Milestones 7/8/9's live-metrics, live-sample-generation, and activation-diagram
visualizations."""
import pytest

torch = pytest.importorskip("torch")

from mtg_rag import registry, train, train_service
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


def test_train_logs_grad_norm_and_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    model, train_ids, val_ids, tokenizer = _tiny_setup()

    run_id = "gen-pretrain-test"
    tcfg = train.TrainConfig(
        batch_size=2, block_size=16, max_steps=3, eval_interval=2, eval_iters=2,
        device=torch.device("cpu"),
    )
    train.train(model, train_ids, val_ids, tcfg, run_id=run_id, log_every=1, tokenizer=tokenizer)
    # train() only appends metrics.jsonl - meta/arch/train.json are what run_pretrain normally
    # writes afterward; _tokens_per_step needs them, so supply the minimal shape directly.
    registry.save_run(
        run_id, meta={"status": "completed"},
        arch={"block_size": 16}, train={"batch_size": 2, "grad_accum_steps": 1},
    )

    status = train_service.get_status(run_id)
    assert any(p.get("gradNorm") is not None for p in status["points"])
    assert any("tokensPerSec" in p for p in status["points"])
    assert len(status["samples"]) >= 1
    assert isinstance(status["samples"][0]["text"], str) and len(status["samples"][0]["text"]) > 0
    # 2 layers (attention, mlp) -> one activation stat per layer, in order.
    assert status["layer_stats"] is not None
    assert len(status["layer_stats"]) == 2
    assert all(isinstance(v, float) and v >= 0 for v in status["layer_stats"])


def test_capture_layer_stats_handles_standalone_norm(tmp_path, monkeypatch):
    """A bare 'norm' layer has no .sublayer to hook - capture_layer_stats must hook its own
    .norm module instead, and the hooks must be fully removed afterward (no leaked overhead)."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    text = "abcdefghijklmnopqrstuvwxyz " * 50
    tokenizer = CharTokenizer.from_text(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size, block_size=16, n_embd=8,
        layers=[{"kind": "attention", "n_head": 2}, {"kind": "norm"}, {"kind": "gated_mlp", "hidden_mult": 2}],
    )
    model = GPT(cfg)
    tcfg = train.TrainConfig(batch_size=2, block_size=16, device=torch.device("cpu"))

    stats = train.capture_layer_stats(model, ids, tcfg, eval_iters=2)
    assert len(stats) == 3
    assert all(isinstance(v, float) and v >= 0 for v in stats)
    for layer in model.transformer.h:
        sub = layer.sublayer if hasattr(layer, "sublayer") else layer.norm
        assert len(sub._forward_hooks) == 0  # hooks removed, no steady-state leak


def test_train_without_tokenizer_logs_no_samples(tmp_path, monkeypatch):
    """tokenizer=None (train()'s default) must not log any sample records - confirms sampling
    is strictly opt-in, not something every caller pays for."""
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    model, train_ids, val_ids, _tokenizer = _tiny_setup()

    run_id = "gen-pretrain-test-nosample"
    tcfg = train.TrainConfig(
        batch_size=2, block_size=16, max_steps=3, eval_interval=2, eval_iters=2,
        device=torch.device("cpu"),
    )
    train.train(model, train_ids, val_ids, tcfg, run_id=run_id, log_every=1)
    registry.save_run(
        run_id, meta={"status": "completed"},
        arch={"block_size": 16}, train={"batch_size": 2, "grad_accum_steps": 1},
    )

    status = train_service.get_status(run_id)
    assert status["samples"] == []
