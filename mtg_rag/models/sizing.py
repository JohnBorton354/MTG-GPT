"""Parameter-count estimation for a GPTConfig, without instantiating a model.

Mirrors the frontend's estimateParamCount (frontend/src/types.ts) exactly, so the CLI's
`train --dry-run` preview and the Build Model tab's live readout always agree before any
nn.Module gets built. gpt.GPT.num_params() gives the exact count for comparison (it'll run a
little higher than this estimate - see that function's docstring for why).

Presets land in the project's 1M-50M parameter budget (see CLAUDE.md goal 2/3).
"""

PRESETS = {
    "nano": dict(n_layer=4, n_head=4, n_embd=128, block_size=256, vocab_size=4096),
    "small": dict(n_layer=6, n_head=8, n_embd=256, block_size=256, vocab_size=8192),
    "medium": dict(n_layer=8, n_head=8, n_embd=384, block_size=384, vocab_size=8192),
    "large": dict(n_layer=12, n_head=8, n_embd=512, block_size=384, vocab_size=8192),
}


def estimate_params(vocab_size, block_size, n_layer, n_embd, **_ignored):
    """vocab + positional embeddings (lm_head is tied to the token embedding, so it's free)
    + n_layer transformer blocks at ~12*n_embd^2 each: QKV-proj + out-proj = 4*n_embd^2, the
    two MLP linears (4x expansion, both directions) = 8*n_embd^2. LayerNorm weights and the
    absence of Linear biases (bias=False throughout, nanoGPT-style) are O(n_embd) and
    intentionally left out of this estimate - see gpt.GPT.num_params() for the exact count."""
    return vocab_size * n_embd + block_size * n_embd + 12 * n_layer * n_embd * n_embd


def describe(tier_or_kwargs):
    """estimate_params for a preset name or an explicit kwargs dict, returning (params, cfg)."""
    cfg = PRESETS[tier_or_kwargs] if isinstance(tier_or_kwargs, str) else dict(tier_or_kwargs)
    return estimate_params(**cfg), cfg
