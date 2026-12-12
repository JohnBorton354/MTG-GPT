"""CPU-only, nano-scale: param-count formula vs. actual module count, forward-shape checks."""
import pytest

torch = pytest.importorskip("torch")

from mtg_rag.models import sizing
from mtg_rag.models.gpt import GPT, GPTConfig


@pytest.mark.parametrize("tier", list(sizing.PRESETS))
def test_param_estimate_matches_exact_count(tier):
    estimate, cfg = sizing.describe(tier)
    model = GPT(GPTConfig(**cfg))
    exact = model.num_params(non_embedding=False)
    # the estimate omits LayerNorm weights (O(n_embd) per block, no Linear biases by default);
    # exact should be a little higher, never lower, and the gap should stay small relative to size
    assert exact >= estimate
    assert exact - estimate < 0.02 * estimate


def test_nano_lands_in_budget():
    estimate, cfg = sizing.describe("nano")
    assert 1_000_000 <= estimate <= 2_000_000


def test_large_lands_under_50m():
    estimate, cfg = sizing.describe("large")
    assert estimate < 50_000_000


def test_n_embd_not_divisible_by_n_head_rejected():
    with pytest.raises(ValueError):
        GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=3, n_embd=10)


def test_forward_shapes_and_loss():
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=8)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    logits, loss = model(idx)
    assert logits.shape == (2, 10, cfg.vocab_size)
    assert loss is None

    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    _, loss = model(idx, targets)
    assert loss is not None and loss.item() > 0


def test_loss_mask_ignores_masked_positions():
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=8)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 10))
    targets_all_masked = torch.full((1, 10), -100, dtype=torch.long)
    _, loss = model(idx, targets_all_masked)
    assert torch.isnan(loss)  # cross_entropy with every position ignored is defined as NaN


def test_generate_appends_requested_tokens():
    cfg = GPTConfig(vocab_size=32, block_size=8, n_layer=1, n_head=1, n_embd=4)
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, 3))
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 8)


def test_a_few_optimizer_steps_reduce_loss_on_a_fixed_batch():
    cfg = GPTConfig(vocab_size=32, block_size=8, n_layer=2, n_head=2, n_embd=16)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    idx = torch.randint(0, cfg.vocab_size, (4, 8))
    targets = torch.randint(0, cfg.vocab_size, (4, 8))

    losses = []
    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        _, loss = model(idx, targets)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert not any(l != l for l in losses)  # never NaN
    assert losses[-1] < losses[0]
