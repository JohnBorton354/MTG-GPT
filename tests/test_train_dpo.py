"""CPU-only tests for train_dpo.py: the pure pairing logic, the hand-rolled sequence log-prob
and DPO loss math, and a tiny end-to-end train_dpo() run confirming the reference model never
moves. No Elasticsearch - same reasoning test_train_embed.py's pair-construction tests use:
_pair_with_mismatches is pure (no ES) and tested directly; build_dpo_examples (the ES-scanning
wrapper around it) stays untested, same as train.py/train_embed.py's own scan-based iterators."""
import copy

import pytest

torch = pytest.importorskip("torch")

from mtg_rag import registry, train_dpo
from mtg_rag.models.gpt import GPT, GPTConfig
from mtg_rag.tokenizer import CharTokenizer


def test_pair_with_mismatches_never_pairs_an_entry_with_itself():
    raw = [(f"Explain {i}.", f"text-{i}") for i in range(12)]
    examples = train_dpo._pair_with_mismatches(raw, seed=0)
    assert len(examples) == len(raw)
    for (prompt, chosen, rejected), (orig_prompt, orig_chosen) in zip(examples, raw):
        assert prompt == orig_prompt
        assert chosen == orig_chosen
        assert rejected != chosen  # never its own text


def test_pair_with_mismatches_is_reproducible_for_a_given_seed():
    raw = [(f"p{i}", f"t{i}") for i in range(8)]
    assert train_dpo._pair_with_mismatches(raw, seed=0) == train_dpo._pair_with_mismatches(raw, seed=0)


def test_pair_with_mismatches_handles_too_few_entries():
    assert train_dpo._pair_with_mismatches([], seed=0) == []
    assert train_dpo._pair_with_mismatches([("p", "t")], seed=0) == []


def test_encode_example_masks_prompt_with_ignore_index():
    tok = CharTokenizer.from_text("abc def ghi ")
    ids, labels = train_dpo._encode_example(tok, "abc", "def", block_size=20)
    n_prompt = len(tok.encode("abc "))
    assert labels[:n_prompt] == [-100] * n_prompt
    assert labels[n_prompt:] == tok.encode("def")
    assert ids == tok.encode("abc " + "def")


def test_encode_example_truncates_to_block_size():
    tok = CharTokenizer.from_text("abcdefghij ")
    ids, labels = train_dpo._encode_example(tok, "abcdefg", "hij", block_size=5)
    assert len(ids) == 5
    assert len(labels) == 5


def test_pad_dpo_batch_pads_with_zero_ids_and_ignore_labels():
    examples = [([1, 2, 3], [-100, -100, 5]), ([4, 5], [-100, 7])]
    ids, labels = train_dpo._pad_dpo_batch(examples, block_size=5, device=torch.device("cpu"))
    assert ids.shape == (2, 5)
    assert labels.shape == (2, 5)
    assert ids[0].tolist() == [1, 2, 3, 0, 0]
    assert labels[0].tolist() == [-100, -100, 5, -100, -100]
    assert ids[1].tolist() == [4, 5, 0, 0, 0]
    assert labels[1].tolist() == [-100, 7, -100, -100, -100]


def _tiny_model():
    text = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789. " * 10
    tok = CharTokenizer.from_text(text)
    cfg = GPTConfig(
        vocab_size=tok.vocab_size, block_size=16, n_embd=8,
        layers=[{"kind": "attention", "n_head": 2}, {"kind": "mlp", "hidden_mult": 2}],
    )
    return GPT(cfg), tok, cfg


def test_sequence_logp_shape_and_masking_excludes_prompt():
    model, tok, cfg = _tiny_model()
    chosen = [train_dpo._encode_example(tok, "abc", "defgh", cfg.block_size)]
    ids, labels = train_dpo._pad_dpo_batch(chosen, cfg.block_size, torch.device("cpu"))
    logp = train_dpo.sequence_logp(model, ids, labels)
    assert logp.shape == (1,)
    # Every log-prob is <= 0 (they're log-probabilities); a fully-masked row would be exactly 0.
    assert logp.item() < 0
    all_masked_labels = torch.full_like(labels, -100)
    assert train_dpo.sequence_logp(model, ids, all_masked_labels).item() == 0.0


def test_dpo_loss_rewards_policy_separating_more_than_reference():
    # If the policy separates chosen from rejected by exactly the same margin the reference
    # already did, the implicit reward diff is 0 -> loss is -logsigmoid(0) == log(2).
    same_margin_loss, margin = train_dpo.dpo_loss(
        torch.tensor([-1.0]), torch.tensor([-2.0]), torch.tensor([-1.0]), torch.tensor([-2.0]), beta=0.1
    )
    assert margin.item() == pytest.approx(0.0)
    assert same_margin_loss.item() == pytest.approx(-torch.nn.functional.logsigmoid(torch.tensor(0.0)).item())

    # Policy now separates MORE than the reference (chosen's margin grew) -> positive implicit
    # reward -> strictly lower loss than the equal-margin case above.
    better_loss, better_margin = train_dpo.dpo_loss(
        torch.tensor([-1.0]), torch.tensor([-3.0]), torch.tensor([-1.0]), torch.tensor([-2.0]), beta=0.1
    )
    assert better_margin.item() > 0
    assert better_loss.item() < same_margin_loss.item()


def test_train_dpo_keeps_reference_model_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    policy, tok, cfg = _tiny_model()
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)
    ref_params_before = [p.detach().clone() for p in ref.parameters()]

    raw = [(f"Explain rule {i}.", f"text about rule number {i} and its effects") for i in range(10)]
    examples = train_dpo._pair_with_mismatches(raw, seed=0)
    chosen = [train_dpo._encode_example(tok, p, c, cfg.block_size) for p, c, _r in examples]
    rejected = [train_dpo._encode_example(tok, p, r, cfg.block_size) for p, _c, r in examples]

    dcfg = train_dpo.DpoTrainConfig(
        batch_size=2, block_size=cfg.block_size, max_steps=4, eval_interval=2, eval_iters=2,
        device=torch.device("cpu"),
    )
    run_id = "gen-dpo-test"
    train_dpo.train_dpo(policy, ref, chosen, rejected, chosen, rejected, dcfg, run_id=run_id, log_every=1)

    for before, after in zip(ref_params_before, ref.parameters()):
        assert torch.equal(before, after)  # the reference model never receives an update

    metrics_path = registry.run_dir(run_id) / "metrics.jsonl"
    assert metrics_path.exists()
    lines = [__import__("json").loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert any("reward_margin" in rec for rec in lines)
    assert any("val_acc" in rec for rec in lines)


def test_train_dpo_respects_should_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "RUNS_DIR", tmp_path)
    policy, tok, cfg = _tiny_model()
    ref = copy.deepcopy(policy)
    raw = [(f"p{i}", f"this is response number {i}") for i in range(10)]
    examples = train_dpo._pair_with_mismatches(raw, seed=0)
    chosen = [train_dpo._encode_example(tok, p, c, cfg.block_size) for p, c, _r in examples]
    rejected = [train_dpo._encode_example(tok, p, r, cfg.block_size) for p, _c, r in examples]

    dcfg = train_dpo.DpoTrainConfig(batch_size=2, block_size=cfg.block_size, max_steps=1000, device=torch.device("cpu"))
    calls = {"n": 0}

    def should_stop():
        calls["n"] += 1
        return calls["n"] > 2

    train_dpo.train_dpo(policy, ref, chosen, rejected, chosen, rejected, dcfg, should_stop=should_stop)
    assert calls["n"] <= 4  # stopped early, nowhere near max_steps=1000
