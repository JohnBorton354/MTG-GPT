"""Parameter-count estimation for a GPTConfig, without instantiating a model.

Mirrors the frontend's layerParamCount/estimateParamCount (frontend/src/types.ts) exactly, so
the CLI's `train --dry-run` preview and the Build Model tab's live readout always agree before
any nn.Module gets built, for *any* architecture - not just the 4 named presets below -
gpt.GPT.num_params() gives the exact count for comparison (it'll run a little higher than this
estimate - see that function's docstring for why: LayerNorm weights and the absence of Linear
biases are O(n_embd) and intentionally left out of this estimate).

Presets land in the project's 1M-50M parameter budget (see CLAUDE.md goal 2/3).
"""


def expand_uniform(n_layer, n_head, hidden_mult=4):
    """The Python mirror of frontend/src/types.ts's `repeat(...)` helper: n_layer repeats of
    [attention, mlp] as an explicit layers list, so the 4 named presets below are just a
    convenience shorthand for a specific heterogeneous stack, not a structurally different kind
    of architecture from a hand-built custom one."""
    layers = []
    for _ in range(n_layer):
        layers.append({"kind": "attention", "n_head": n_head})
        layers.append({"kind": "mlp", "hidden_mult": hidden_mult})
    return layers


PRESETS = {
    "nano": dict(layers=expand_uniform(4, 4), n_embd=128, block_size=256, vocab_size=4096),
    "small": dict(layers=expand_uniform(6, 8), n_embd=256, block_size=256, vocab_size=8192),
    "medium": dict(layers=expand_uniform(8, 8), n_embd=384, block_size=384, vocab_size=8192),
    "large": dict(layers=expand_uniform(12, 8), n_embd=512, block_size=384, vocab_size=8192),
}


def layer_param_count(spec, n_embd):
    """Per-kind parameter formula - keep in lockstep with frontend/src/types.ts's
    layerParamCount, including the GQA/depthwise cost reductions."""
    kind = spec["kind"]
    if kind in ("attention", "local_attention"):
        n_head = spec["n_head"]
        n_kv_head = spec.get("n_kv_head") or n_head
        # Q-proj (d^2) + out-proj (d^2), always full width; K/V-proj shrink together with the
        # kv-head share - collapses to the original flat 4*d^2 when n_kv_head == n_head.
        return 2 * n_embd * n_embd + 2 * (n_kv_head / n_head) * n_embd * n_embd
    if kind == "mlp":
        return 2 * spec["hidden_mult"] * n_embd * n_embd
    if kind == "gated_mlp":
        # Gate + up projections (2x) plus the down projection (1x) = 3x, vs. plain mlp's 2x.
        return 3 * spec["hidden_mult"] * n_embd * n_embd
    if kind == "conv1d":
        if spec.get("depthwise"):
            return spec["kernel_size"] * n_embd  # one filter per channel, no cross-channel mixing
        return spec["kernel_size"] * n_embd * n_embd  # full-channel conv
    if kind == "norm":
        return 2 * n_embd  # learned scale + bias only
    raise ValueError(f"unknown layer kind: {kind!r}")


def estimate_params(vocab_size, block_size, n_embd, layers=None, n_layer=None, n_head=None, **_ignored):
    """vocab + positional embeddings (lm_head is tied to the token embedding, so it's free) +
    the sum of every layer's own param cost.

    Accepts either an explicit `layers` list (the GPT world - any heterogeneous stack) or a
    flat `n_layer`/`n_head` pair (expanded via expand_uniform) for callers still on the older,
    uniform-only shape - e.g. models/encoder.py's ENCODER_PRESETS, which describes a plain
    repeated bidirectional-attention+MLP stack with no per-layer heterogeneity of its own and so
    has no need for the full layers-list shape."""
    if layers is None:
        if n_layer is None or n_head is None:
            raise TypeError("estimate_params needs either `layers` or both `n_layer` and `n_head`")
        layers = expand_uniform(n_layer, n_head)
    fixed = vocab_size * n_embd + block_size * n_embd
    return fixed + sum(layer_param_count(spec, n_embd) for spec in layers)


def describe(tier_or_kwargs):
    """estimate_params for a preset name or an explicit kwargs dict, returning (params, cfg)."""
    cfg = PRESETS[tier_or_kwargs] if isinstance(tier_or_kwargs, str) else dict(tier_or_kwargs)
    return estimate_params(**cfg), cfg
