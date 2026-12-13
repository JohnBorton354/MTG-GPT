"""CPU-only, nano-scale: mirrors test_models.py's structure for the bidirectional encoder."""
import pytest

torch = pytest.importorskip("torch")

from mtg_rag.models import sizing
from mtg_rag.models.encoder import ENCODER_PRESETS, Encoder, EncoderConfig
from mtg_rag.train_embed import info_nce_loss


@pytest.mark.parametrize("tier", list(ENCODER_PRESETS))
def test_param_estimate_matches_exact_count(tier):
    cfg = ENCODER_PRESETS[tier]
    estimate = sizing.estimate_params(**cfg)
    model = Encoder(EncoderConfig(**cfg))
    exact = model.num_params(non_embedding=False)
    # same gap as GPT's equivalent test: the estimate omits LayerNorm weights and (with
    # bias=False) Linear biases, so exact should be a little higher, never lower.
    assert exact >= estimate
    assert exact - estimate < 0.02 * estimate


def test_n_embd_not_divisible_by_n_head_rejected():
    with pytest.raises(ValueError):
        EncoderConfig(vocab_size=64, block_size=16, n_layer=1, n_head=3, n_embd=10)


def _cfg(**overrides):
    base = dict(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=8)
    base.update(overrides)
    return EncoderConfig(**base)


def test_forward_shape():
    cfg = _cfg()
    model = Encoder(cfg)
    idx = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    mask = torch.ones(3, cfg.block_size, dtype=torch.bool)
    mask[:, 10:] = False  # pretend the last few positions of every row are padding
    pooled = model(idx, attention_mask=mask)
    assert pooled.shape == (3, cfg.n_embd)
    assert not torch.isnan(pooled).any()


def test_padding_mask_ignored_in_pooling():
    """Two rows share an identical real-token prefix but differ in whatever filler sits in the
    padded tail; pooled through the same model under the same mask, they must produce identical
    embeddings - proof the padding mask actually keeps padding from leaking into the pooled
    vector, rather than merely inspecting internals."""
    cfg = _cfg()
    model = Encoder(cfg)
    model.eval()  # dropout=0.0 already, but eval() rules out any doubt
    real_len = 6
    prefix = torch.randint(0, cfg.vocab_size, (1, real_len))
    tail_a = torch.randint(0, cfg.vocab_size, (1, cfg.block_size - real_len))
    tail_b = torch.randint(0, cfg.vocab_size, (1, cfg.block_size - real_len))
    idx = torch.cat([torch.cat([prefix, tail_a], dim=1), torch.cat([prefix, tail_b], dim=1)], dim=0)
    mask = torch.zeros(2, cfg.block_size, dtype=torch.bool)
    mask[:, :real_len] = True
    pooled = model(idx, attention_mask=mask)
    assert torch.allclose(pooled[0], pooled[1], atol=1e-5)


def test_info_nce_rewards_aligned_pairs_over_shuffled():
    torch.manual_seed(0)
    B, D = 8, 16
    emb = torch.randn(B, D)
    aligned_loss = info_nce_loss(emb, emb.clone(), temperature=0.07).item()
    shuffled = emb[torch.randperm(B)]
    shuffled_loss = info_nce_loss(emb, shuffled, temperature=0.07).item()
    assert aligned_loss < 0.1
    assert aligned_loss < shuffled_loss
