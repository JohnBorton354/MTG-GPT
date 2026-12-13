"""A decoder-only transformer (nanoGPT-style), sized to land in 1M-50M params, built from an
arbitrary ordered sequence of heterogeneous sublayers rather than one homogeneous repeated block.

GPTConfig.layers is the same shape the frontend's ArchConfig.layers designs - a plain list of
layer-spec dicts (e.g. {"kind": "attention", "n_head": 8}), kept as dicts rather than a dataclass
hierarchy specifically because registry.py's save_run does `arch=vars(gcfg)` then raw json.dumps
with no custom encoder; a dataclass list there would raise TypeError at save time. GPT.__init__
is the class that dispatches each spec to the right nn.Module and wires the whole stack together;
forward()/generate()/num_params() stay fully agnostic to what's actually in the stack, since every
entry - whatever it's built from - is just a (B, T, C) -> (B, T, C) callable by the time the list
is assembled.

Causal self-attention masks each token to attend only to positions <= itself, since the model
generates one token at a time; this is the opposite of the bidirectional encoder planned for the
embedding model (Phase 5), which attends over the whole input because it only ever produces one
pooled vector, never generates token-by-token.

This file is deliberately over-commented relative to normal production code: one of this
project's explicit learning goals (see CLAUDE.md) is building real depth in PyTorch, not just
calling it as a black box. Every layer, tensor op, and autograd mechanism below is explained
inline the first time it appears, including the "boring" plumbing (buffers vs. parameters,
module containers, in-place init) that tutorials often skip past.

Shape convention used throughout: B = batch size, T = sequence length ("time"), C = channel
count (== n_embd, the embedding width). Comments abbreviate tensor shapes as (B, T, C) etc.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """Plain dataclass, not an nn.Module - it carries no tensors, just the data that describes
    the architecture's shape, so it can be freely copied/serialized to JSON (registry.py writes
    one of these verbatim as a run's arch.json) before any PyTorch object exists.

    layers: an ordered list of plain dicts, one per sublayer, e.g.
        [{"kind": "attention", "n_head": 4}, {"kind": "mlp", "hidden_mult": 4}, ...]
    Recognized kinds and their spec keys - see LAYER_BUILDERS/LAYER_VALIDATORS below for the
    authoritative per-kind behavior:
        attention / local_attention : n_head, n_kv_head (optional, default n_head),
                                       window_size (local_attention only; None for attention)
        mlp                         : hidden_mult
        gated_mlp                   : hidden_mult
        conv1d                      : kernel_size, depthwise (optional, default False)
        norm                        : variant ("layer" | "rms", optional, default "layer") -
                                       the only kind with NO wrapping residual (see StandaloneNorm)
    """

    vocab_size: int
    block_size: int  # max sequence length the positional embedding table supports
    layers: list  # list[dict] - see docstring above
    n_embd: int  # embedding width (== "C" in shape comments below)
    dropout: float = 0.0
    bias: bool = False  # nanoGPT finding: no Linear/LayerNorm biases trains just as well, fewer params

    def __post_init__(self):
        # dataclasses run __post_init__ right after the generated __init__ assigns all the
        # fields above, so this is the right place for cross-field validation.
        if not self.layers:
            raise ValueError("GPTConfig.layers must be non-empty")
        known_kinds = set(LAYER_BUILDERS) | {"norm"}
        for i, spec in enumerate(self.layers):
            kind = spec.get("kind")
            if kind not in known_kinds:
                raise ValueError(f"layer {i}: unknown kind {kind!r} (expected one of {sorted(known_kinds)})")
            err = LAYER_VALIDATORS.get(kind, lambda _spec, _config: None)(spec, self)
            if err:
                raise ValueError(f"layer {i} ({kind}): {err}")


class LayerNorm(nn.Module):
    """nn.LayerNorm doesn't support bias=None; this does, so GPTConfig.bias=False actually
    removes the bias parameters instead of just zeroing them.

    Layer norm itself: for each token's embedding vector independently (not across the batch,
    not across time - that's what makes it "layer" norm rather than "batch" norm), subtract
    the mean and divide by the standard deviation across the C channels, then apply a learned
    per-channel scale (weight) and shift (bias). This keeps activations in a stable range as
    they flow through many stacked sublayers, which is what makes deep transformers trainable.
    """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class RMSNorm(nn.Module):
    """The other half of GPTConfig.layers' "norm" kind's variant choice. LayerNorm does two
    reductions per token - subtract the mean (centering), then divide by the standard deviation
    (scaling) - before applying a learned scale and shift. RMSNorm drops the centering step
    entirely: it divides by the root-mean-square of the channels (no mean subtraction) and
    applies only a learned scale, no shift. That's one reduction instead of two and one learned
    vector instead of two, at the cost of a (small, empirically near-negligible) loss of the
    "re-centering" effect. This is what most current-generation LLMs (Llama, Mistral, ...) use in
    place of LayerNorm; the two are close enough in practice that this project exposes the choice
    per standalone-norm block rather than picking one and hardcoding it everywhere.
    """

    def __init__(self, ndim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.eps = eps

    def forward(self, x):
        # pow(2).mean(-1) is the mean squared value per token (the "mean square" in
        # "root-mean-square"); add(eps) guards the sqrt below against a zero vector; dividing x
        # by that root rescales each token's vector to unit RMS before the learned scale.
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


def _make_norm(n_embd, bias, variant="layer"):
    """Dispatch on StandaloneNorm's variant string to the actual norm class - the one place
    "layer" vs. "rms" gets resolved, so both PreNormResidual (always LayerNorm internally) and
    StandaloneNorm (either, per spec) can't drift into separately re-implementing the choice."""
    if variant == "rms":
        return RMSNorm(n_embd)
    return LayerNorm(n_embd, bias)


class PreNormResidual(nn.Module):
    """Generic "pre-norm residual" wrapper: x = x + sublayer(norm(x)). Every mixing kind
    (attention, local_attention, mlp, gated_mlp, conv1d) is built once by its own constructor
    below, then wrapped in exactly one of these - this is the one place "normalize, run the
    sublayer, add the result back onto the un-normalized input" is written, instead of that
    pattern being inlined twice (once for attention, once for mlp) the way a fixed Block used to.
    The `x +` part is the actual residual/skip connection - it gives gradients a direct,
    unimpeded path backward through every sublayer during backprop (autograd can route a
    gradient straight through a `+` to both of its inputs unchanged), which is what makes
    networks with many stacked sublayers trainable at all.

    The internal norm here is always plain LayerNorm (not RMSNorm) - the "layer" vs "rms" choice
    the frontend exposes is scoped to the standalone "norm" layer kind (StandaloneNorm below),
    not to every sublayer's own internal pre-norm, to keep the default path's behavior unchanged.
    """

    def __init__(self, n_embd, bias, sublayer):
        super().__init__()
        self.norm = LayerNorm(n_embd, bias)
        self.sublayer = sublayer

    def forward(self, x):
        return x + self.sublayer(self.norm(x))


class StandaloneNorm(nn.Module):
    """The "norm" layer kind: x = norm(x), no sublayer, no residual add. This isn't a new
    invention - it's exactly how the model's final `ln_f` already behaves (normalize right
    before the output head, nothing added back) - this class just makes that same "bare
    normalization, no residual" pattern selectable anywhere mid-stack, not only at the end.
    Stacking two of these back to back is nearly a no-op beyond the learned affine (an
    already-normalized vector has ~zero mean/unit variance, so renormalizing again does little);
    it's more useful placed right after the embedding, or between two structurally different
    sub-stacks, than wedged between every pair of mixing layers.
    """

    def __init__(self, n_embd, bias, variant="layer"):
        super().__init__()
        self.norm = _make_norm(n_embd, bias, variant)

    def forward(self, x):
        return self.norm(x)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention: at each position, look back at all earlier positions
    (and itself) and compute a weighted average of their value vectors, where the weights come
    from how well that position's "query" matches each earlier position's "key". Also backs the
    "local_attention" layer kind (window_size set) and grouped-query/multi-query attention
    (n_kv_head < n_head) - both are parameterizations of this one class, not separate mechanisms.
    """

    def __init__(self, n_embd, n_head, block_size, dropout, bias, n_kv_head=None, window_size=None):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head or n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.window_size = window_size
        head_dim = n_embd // n_head
        # One Linear projecting to n_embd (Q) + 2*n_kv_head*head_dim (K, V) computes all three
        # projections in a single matmul (cheaper than three separate ones). When n_kv_head ==
        # n_head (the default - standard multi-head attention, zero behavior change from before
        # grouped-query attention existed) this is exactly n_embd + 2*n_embd = 3*n_embd, an equal
        # three-way split; it only becomes an *unequal* split once n_kv_head < n_head shrinks the
        # K/V share. Q always stays n_head*head_dim == n_embd wide; only K/V shrink.
        kv_width = 2 * self.n_kv_head * head_dim
        self.c_attn = nn.Linear(n_embd, n_embd + kv_width, bias=bias)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.flash = hasattr(F, "scaled_dot_product_attention")
        # A combined causal + (optional) sliding-window mask, precomputed once at init rather
        # than rebuilt every forward call. Always registered (not only when flash is
        # unavailable) because window_size needs it regardless of flash support, and the memory
        # cost (block_size^2 floats) is small at this project's scale.
        mask = torch.tril(torch.ones(block_size, block_size))
        if window_size is not None:
            # torch.triu(..., diagonal=-(window_size-1)) is 1 wherever j >= i-(window_size-1),
            # i.e. "not too far in the past"; multiplied against the causal tril, the combination
            # keeps exactly mask[i,j] == 1 iff j <= i AND i-j < window_size - a causal window.
            mask = mask * torch.triu(torch.ones(block_size, block_size), diagonal=-(window_size - 1))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.size()  # x: (batch, sequence length, embedding width)
        head_dim = C // self.n_head
        kv_dim = self.n_kv_head * head_dim
        # Unequal split: Q always gets the full n_embd; K and V each get n_kv_head*head_dim,
        # which equals n_embd only when n_kv_head == n_head (the old, still-default, behavior).
        q, k, v = self.c_attn(x).split([self.n_embd, kv_dim, kv_dim], dim=2)

        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_kv_head, head_dim).transpose(1, 2)  # (B, n_kv_head, T, head_dim)
        v = v.view(B, T, self.n_kv_head, head_dim).transpose(1, 2)

        if self.n_kv_head != self.n_head:
            # Grouped-query attention: expand each of the n_kv_head key/value heads to cover
            # n_head // n_kv_head query heads, via repeat_interleave (NOT .repeat/tile - that
            # would reorder which query heads line up with which kv head; repeat_interleave
            # keeps each kv head's block of query heads contiguous: [kv0,kv0,kv1,kv1,...]).
            # Guarded behind this if so the common n_kv_head==n_head path pays no extra copy.
            # (PyTorch 2.5+'s F.scaled_dot_product_attention(enable_gqa=True) does this
            # repeat internally - not used here, for the same "show the mechanism once" reason
            # CLAUDE.md asks for elsewhere in this file.)
            groups = self.n_head // self.n_kv_head
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)

        # local_attention (window_size is not None) always takes the manual path below: an
        # explicit attn_mask tensor doesn't reliably keep F.scaled_dot_product_attention's
        # fastest fused kernel (is_causal=True and "no mask" are the cases that do), and at this
        # project's block_size (256-384) the O(T^2) cost the fused kernel exists to avoid is
        # negligible either way - a deliberate tradeoff, not a missed optimization.
        if self.flash and self.window_size is None:
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concat heads back into one vector
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """The vanilla "feedforward" sublayer: expand to hidden_mult*d width, nonlinearity, project
    back down. Operates on each position independently - no mixing across time here, which is
    why a PreNormResidual-wrapped attention sublayer is still needed elsewhere in the stack for
    any cross-position mixing to happen at all."""

    def __init__(self, n_embd, hidden_mult, bias, dropout):
        super().__init__()
        hidden = hidden_mult * n_embd
        self.c_fc = nn.Linear(n_embd, hidden, bias=bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class GatedMLP(nn.Module):
    """SwiGLU-style gated feedforward (Llama/Mistral's feedforward sublayer): two separate
    up-projections instead of one - a "gate" and a "value" - where the gate (passed through
    SiLU) elementwise-multiplies the value before the down-projection. This is strictly more
    expressive per hidden width than the plain MLP above (the gate lets the sublayer learn to
    selectively suppress/pass each hidden unit, rather than always passing every unit through
    one fixed nonlinearity), at 3*hidden_mult*d^2 params instead of 2*hidden_mult*d^2 - 50% more
    for the same hidden_mult. Real SwiGLU usage (e.g. Llama) compensates by shrinking hidden_mult
    to roughly 8/3 instead of 4 so a straight mlp->gated_mlp swap lands near param-neutral; this
    project's frontend defaults new gated_mlp layers to hidden_mult=3 for the same reason (see
    types.ts's defaultLayer), though the field is still freely editable.
    """

    def __init__(self, n_embd, hidden_mult, bias, dropout):
        super().__init__()
        hidden = hidden_mult * n_embd
        self.gate_proj = nn.Linear(n_embd, hidden, bias=bias)
        self.up_proj = nn.Linear(n_embd, hidden, bias=bias)
        self.silu = nn.SiLU()
        self.c_proj = nn.Linear(hidden, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.silu(self.gate_proj(x)) * self.up_proj(x)))


class CausalConv1d(nn.Module):
    """1D convolution as a token-mixing sublayer: a fixed-window local mixing mechanism (like an
    n-gram filter) instead of attention's global, data-dependent mixing - cheaper, but can't see
    past its kernel width regardless of how far back the window could in principle reach.

    depthwise=False (default, matches the original cost model): a full-channel conv - each of
    the d output channels learns its own (kernel_size x d) filter over *every* input channel, so
    it can mix across channels as well as across time, at kernel_size*d^2 params (nn.Conv1d's
    groups=1).
    depthwise=True: each channel gets its own independent kernel_size-length filter with zero
    cross-channel mixing (nn.Conv1d's groups=n_embd) - kernel_size*d params, far cheaper, but a
    strictly weaker sublayer in isolation since it genuinely cannot combine information across
    channels at all (every other kind in this file can); the UI surfaces this tradeoff directly
    rather than leaving it implicit.

    Named self.c_proj (not self.conv) so this sublayer's one learnable projection participates
    in GPT's residual-init-scaling convention the same way attention's/mlp's final linear does -
    nn.init.normal_ doesn't care that this parameter's shape is a conv kernel rather than a plain
    matrix, only the name is checked.
    """

    def __init__(self, n_embd, kernel_size, bias, dropout, depthwise=False):
        super().__init__()
        self.kernel_size = kernel_size
        groups = n_embd if depthwise else 1
        self.c_proj = nn.Conv1d(n_embd, n_embd, kernel_size, groups=groups, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # nn.Conv1d expects (B, C, T) (channels before time), the opposite of this model's
        # (B, T, C) convention everywhere else - transpose in, transpose back out.
        x_t = x.transpose(1, 2)
        # Left-pad by kernel_size-1 (and only on the left) before a conv with padding=0: output
        # position i then depends only on input positions [i-(kernel_size-1), i], which is
        # exactly "causal" - no padding on the right means no future position ever leaks in.
        x_t = F.pad(x_t, (self.kernel_size - 1, 0))
        y = self.c_proj(x_t).transpose(1, 2)
        return self.dropout(y)


# ---------- layer-spec dispatch: kind string -> (builder, validator) ----------
#
# Mirrors the frontend's LAYER_KINDS/layerParamCount (types.ts) one-to-one: the same kind
# strings, the same per-kind size fields. Adding a new kind here is "two new dict entries," not
# a growing if/elif chain in GPTConfig.__post_init__ or GPT.__init__.


def _build_attention(spec, config):
    """Builds a CausalSelfAttention from one layer spec (kind "attention" or "local_attention").
    The global config supplies n_embd/block_size/dropout/bias; the per-layer spec supplies
    n_head and the optional n_kv_head/window_size - this is why the same builder backs both
    layer kinds (see LAYER_BUILDERS below)."""
    return CausalSelfAttention(
        n_embd=config.n_embd, n_head=spec["n_head"], block_size=config.block_size,
        dropout=config.dropout, bias=config.bias,
        n_kv_head=spec.get("n_kv_head"), window_size=spec.get("window_size"),
    )


def _build_mlp(spec, config):
    """Builds the plain feedforward sublayer for a "mlp" layer spec."""
    return MLP(config.n_embd, spec["hidden_mult"], config.bias, config.dropout)


def _build_gated_mlp(spec, config):
    """Builds the SwiGLU-style feedforward sublayer for a "gated_mlp" layer spec."""
    return GatedMLP(config.n_embd, spec["hidden_mult"], config.bias, config.dropout)


def _build_conv1d(spec, config):
    """Builds the 1D-convolution sublayer for a "conv1d" layer spec."""
    return CausalConv1d(
        config.n_embd, spec["kernel_size"], config.bias, config.dropout,
        depthwise=spec.get("depthwise", False),
    )


LAYER_BUILDERS = {
    "attention": _build_attention,
    "local_attention": _build_attention,  # same class, window_size (absent vs. set) is the only difference
    "mlp": _build_mlp,
    "gated_mlp": _build_gated_mlp,
    "conv1d": _build_conv1d,
}


def _validate_attention(spec, config):
    """Called from GPTConfig.__post_init__ for every "attention"/"local_attention" layer spec.
    Returns an error string (shown to the user as part of a ValueError) or None if the spec is
    usable - catching a bad n_head/n_kv_head choice here, at config-construction time, rather
    than letting it surface later as a confusing shape-mismatch deep inside forward()."""
    n_head = spec.get("n_head")
    if not n_head or config.n_embd % n_head != 0:
        return f"n_embd ({config.n_embd}) must be divisible by n_head ({n_head})"
    n_kv_head = spec.get("n_kv_head") or n_head
    if n_head % n_kv_head != 0:
        return f"n_head ({n_head}) must be divisible by n_kv_head ({n_kv_head})"
    return None


LAYER_VALIDATORS = {
    "attention": _validate_attention,
    "local_attention": _validate_attention,
}


class GPT(nn.Module):
    """The generator model: a decoder-only transformer that predicts the next token at every
    position, built from whatever ordered list of sublayers GPTConfig.layers describes.

    How to use it:
        cfg = GPTConfig(**sizing.PRESETS["nano"], vocab_size=tokenizer.vocab_size)
        model = GPT(cfg)
        logits, loss = model(input_ids, targets=next_token_ids)  # training: loss is not None
        logits, _ = model(input_ids)                              # inference: no targets, no loss
        generated_ids = model.generate(input_ids, max_new_tokens=50)
    See train.py's train()/run_pretrain() for the actual training loop that calls this, and
    generate()'s own docstring below for sampling.

    Theory, end to end: an input token id is looked up in a learned embedding table (wte) and
    combined with a learned "where am I in the sequence" embedding (wpe); the resulting vector
    at each position is repeatedly transformed by the sublayer stack (attention lets positions
    exchange information with each other; MLP/gated_mlp/conv1d each independently reshape a
    single position's vector; see each sublayer class's own docstring for specifics); a final
    LayerNorm then the tied lm_head projects each position's vector back out to a score per
    vocabulary entry, which cross-entropy compares against the true next token during training.
    Every sublayer is wrapped in a residual connection (PreNormResidual), which is what makes a
    stack this deep trainable at all - see that class's docstring for why.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        def build_entry(spec):
            if spec["kind"] == "norm":
                return StandaloneNorm(config.n_embd, config.bias, spec.get("variant", "layer"))
            sublayer = LAYER_BUILDERS[spec["kind"]](spec, config)
            return PreNormResidual(config.n_embd, config.bias, sublayer)

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embedding
                wpe=nn.Embedding(config.block_size, config.n_embd),  # positional embedding
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(build_entry(spec) for spec in config.layers),
                ln_f=LayerNorm(config.n_embd, config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: this doesn't copy wte's weight into lm_head, it makes both attributes
        # point at the exact same nn.Parameter tensor object. Any gradient computed via either
        # usage accumulates into that one shared tensor - justified both by a known quality
        # improvement (Press & Wolf 2016) and, for this project's tight parameter budget, by
        # halving the cost of the single largest pair of tensors in a small model.
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # GPT-2 trick: scale down c_proj's init further per residual-adding sublayer, since each
        # one adds a residual on top of all previous ones - without this, activation variance
        # grows with depth. n_residual_layers counts only the sublayers that actually write back
        # into the residual stream (every PreNormResidual - attention/local_attention/mlp/
        # gated_mlp/conv1d, in any mix and order) - StandaloneNorm ("norm") layers contribute
        # zero residual writes and are excluded, which is why this can't just be len(config.layers)
        # or a leftover single "n_layer" field once the stack is heterogeneous.
        n_residual_layers = sum(1 for spec in config.layers if spec["kind"] != "norm")
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * max(1, n_residual_layers)))

    def _init_weights(self, module):
        """Called once per submodule by self.apply() above: a small-std normal init for every
        Linear/Conv1d/Embedding weight, zero for biases. isinstance checks let one function
        apply different schemes to different layer types; LayerNorm/RMSNorm are left at their
        already-correct defaults (weight=1, bias=0) by simply not matching either branch."""
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        """Exact parameter count. non_embedding=True (the usual way these are reported)
        excludes the positional embedding, since the token embedding is tied to lm_head and
        so already counts as "the output layer" rather than pure input lookup."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None):
        """idx: (B, T) integer token ids. targets: (B, T) integer token ids (idx shifted one
        position right), or None at inference time when there's nothing to grade against.

        Returns (logits, loss): logits is always (B, T, vocab_size) - a score per possible next
        token, at every position, regardless of whether targets was given. loss is None unless
        targets is given; the function never computes a loss unasked, which is what lets the
        exact same forward() serve both training (called with targets) and generation (called
        without, see generate() below) without a separate "inference mode" code path.
        """
        device = idx.device
        b, t = idx.size()
        if t > self.config.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.config.block_size}")
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)  # (B, T, C): what each token is
        pos_emb = self.transformer.wpe(pos)  # (T, C): where each position is
        # tok_emb + pos_emb: (B, T, C) + (T, C) relies on broadcasting - PyTorch implicitly
        # treats the missing leading batch dimension on pos_emb as size 1 and repeats it across
        # all B batch elements, without actually allocating B copies in memory.
        x = self.transformer.drop(tok_emb + pos_emb)
        for layer in self.transformer.h:
            x = layer(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size): a score per possible next token, per position

        loss = None
        if targets is not None:
            # F.cross_entropy expects (N, num_classes) predictions and (N,) integer labels, so
            # the (B, T, vocab_size) logits and (B, T) targets both get flattened with .view() to
            # merge batch and time into one dimension of B*T independent next-token predictions.
            # ignore_index=-100 is the SFT loss mask: positions set to -100 (the prompt span)
            # contribute no gradient, so the model is only graded on generating the answer.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: repeatedly predict the next token and append it, one token
        at a time, feeding the growing sequence back in as context for the next prediction.

        idx: (B, T0) integer token ids to continue from (the "prompt"). Returns (B, T0 +
        max_new_tokens). temperature scales the logits before softmax - below 1.0 sharpens the
        distribution toward the model's top choices (less random), above 1.0 flattens it (more
        random); top_k, if given, restricts sampling to only the k highest-probability tokens at
        each step, zeroing out the rest. @torch.no_grad() disables autograd's bookkeeping (the
        computation graph .backward() would otherwise walk) for this whole function - generation
        never calls .backward(), so building that graph across many sequential forward passes
        would be pure wasted memory.
        """
        for _ in range(max_new_tokens):
            # Once the running sequence is longer than block_size, the positional embedding
            # table (sized exactly block_size) has no entry for later positions - so only the
            # most recent block_size tokens are fed in, a sliding context window.
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            # Only the *last* position's logits predict the next token.
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                # torch.topk's v[:, [-1]] (a list, not a bare -1) keeps the result 2D - (B, 1) -
                # so it broadcasts against the full (B, vocab_size) logits in the comparison
                # below. Anything below the k-th largest value gets set to -inf, so softmax
                # assigns it exactly zero probability: "top-k filtering."
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size) probability distribution per sequence
            # torch.multinomial draws one index per row according to that row's probabilities -
            # this is the actual randomness in generation; argmax would instead always pick the
            # single most likely token (greedy decoding, equivalent to temperature -> 0).
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # append along the time axis for the next iteration
        return idx
