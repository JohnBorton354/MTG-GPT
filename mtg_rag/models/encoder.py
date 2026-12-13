"""A bidirectional transformer encoder, trained with a contrastive objective to produce one
embedding vector per input text (Phase 5 - see gpt.py's module docstring for how this contrasts
with that file's causal decoder).

Where this differs from models/gpt.py, mechanically:

1. No causal mask. Every position attends to every *other* position too, not just earlier ones -
   appropriate here because this model never generates token-by-token; it only ever collapses a
   whole input down to a single pooled vector; there is no "future" to hide from position i.
2. Real padding. GPT pretraining never pads anything - it samples fixed-length crops out of one
   continuous token stream, so every position in every batch element is "real" by construction.
   This model instead batches independent, variably-long card/rule texts together, so shorter
   examples need padding up to the batch's block_size and the model needs an explicit mask to
   keep that padding from contaminating both attention and the final pooled vector.
3. Mean pooling. GPT's forward() returns per-position next-token logits, shape (B, T, vocab) -
   there's no "the" output, every position produces its own prediction. This model instead needs
   to go from (B, T, C) down to one vector per sequence, (B, C) - mean pooling is how.

LayerNorm and MLP are imported from gpt.py unchanged: a pre-norm residual feedforward block is
architecture-agnostic, nothing about it depends on whether attention (the other sub-layer) is
causal or bidirectional.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from .gpt import MLP, LayerNorm


@dataclass
class EncoderConfig:
    """Same shape as gpt.GPTConfig, deliberately kept as an independent dataclass rather than a
    shared base class - registry.py writes vars(cfg) straight to arch.json as plain JSON, and
    keeping the two configs structurally decoupled means a future field added to one (e.g.
    proj_dim here) can never accidentally leak into the other's serialized shape."""

    vocab_size: int
    block_size: int  # max sequence length this encoder will pad/truncate inputs to
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float = 0.0
    bias: bool = False
    proj_dim: int | None = None  # optional small linear head after pooling; None = off

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")


class BidirectionalSelfAttention(nn.Module):
    """Multi-head self-attention with no causal restriction: every position may attend to every
    other position (including itself), subject only to the padding mask below.

    Compare to gpt.CausalSelfAttention, which this mirrors almost exactly except for that one
    difference - see this class's forward() for where the two actually diverge.
    """

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.flash = hasattr(F, "scaled_dot_product_attention")
        # No causal_mask buffer here at all - unlike CausalSelfAttention, there is no fixed
        # structural mask to precompute; the only masking this class ever applies is the
        # per-batch padding mask passed into forward(), which varies batch to batch and so can't
        # be registered once up front the way the causal triangle could.

    def forward(self, x, attention_mask=None):
        """attention_mask: (B, T) bool, True = real token, False = padding. None means "every
        position is real" (e.g. the caller already trimmed to one un-padded batch).

        Only *keys* need masking here, not queries: a padded position's own output row still
        gets computed (it attends over whatever real keys exist, same as any other row), but
        nothing downstream ever reads that row - Encoder.forward's pooling step below excludes
        padded positions by the same mask - so there is no need to separately suppress padded
        *queries*. This is also why forward() never raises if attention_mask is partly False in
        every row except the pooling caller's responsibility to exclude those rows' contribution.
        Every row must still have at least one True position, or that row's keys are all masked
        out and softmax would divide 0/0 into NaN; pair construction in train_embed.py guarantees
        this by discarding any empty anchor/positive text before it ever reaches a tokenizer.
        """
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        if attention_mask is not None:
            # (B, T) -> (B, 1, 1, T): one singleton dim to broadcast across every head, another
            # to broadcast across every query position - every query row shares the same set of
            # maskable keys, so there is nothing per-query to vary here.
            key_mask = attention_mask[:, None, None, :]
        else:
            key_mask = None

        if self.flash:
            # Unlike CausalSelfAttention, is_causal is always False here - attend over the whole
            # input, not just earlier positions. SDPA accepts a boolean attn_mask directly (True
            # = keep, False = mask out with an internal -inf-equivalent), so key_mask needs no
            # conversion to float before being passed in.
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=key_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / (head_dim**0.5))
            if key_mask is not None:
                att = att.masked_fill(~key_mask, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))


class EncoderBlock(nn.Module):
    """One encoder block: bidirectional attention then MLP, same pre-norm residual shape as
    gpt.Block - only the attention sub-layer differs between the two."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = BidirectionalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        # gpt.MLP takes its size/behavior as plain positional args now (not a config object),
        # since GPT itself builds heterogeneous per-layer MLPs with varying hidden_mult; this
        # encoder has no equivalent per-layer tuning yet, so hidden_mult=4 (GPT's own preset
        # default) is hardcoded here rather than threaded through EncoderConfig.
        self.mlp = MLP(config.n_embd, 4, config.bias, config.dropout)

    def forward(self, x, attention_mask=None):
        x = x + self.attn(self.ln_1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.ln_2(x))  # MLP is per-position, independent of any mask
        return x


class Encoder(nn.Module):
    """The embedding model itself: wraps a stack of EncoderBlocks (bidirectional attention + MLP)
    between a token/positional embedding and a mean-pooling step, turning any input text into one
    fixed-size vector.

    How to use it:
        cfg = EncoderConfig(**ENCODER_PRESETS["nano"], vocab_size=tokenizer.vocab_size)
        model = Encoder(cfg)
        vecs = model(token_ids, attention_mask=mask)  # (B, n_embd) or (B, proj_dim)
    It's never called directly with a loss the way GPT is - train_embed.py's info_nce_loss
    consumes the (B, C) vectors this returns two calls at a time (once for the "anchor" batch,
    once for the "positive" batch - see that file for the contrastive training loop and the
    theory behind why two differently-shaped texts end up close together in this vector space).

    Theory, in one line: GPT learns "predict the next token"; this model instead learns
    "produce a vector such that texts describing the same thing end up close together and
    texts describing different things end up far apart" - a representation-learning objective
    rather than a generative one, which is why its forward() has no loss of its own (see
    train_embed.info_nce_loss) and no lm_head (see the comment on self.proj below for why).
    """

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(EncoderBlock(config) for _ in range(config.n_layer)),
                ln_f=LayerNorm(config.n_embd, config.bias),
            )
        )
        # No lm_head, no weight tying: this model's output is a pooled vector, not a
        # per-position distribution over the vocabulary, so there is nothing to tie the token
        # embedding to.
        self.proj = nn.Linear(config.n_embd, config.proj_dim, bias=False) if config.proj_dim else None

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

    def _init_weights(self, module):
        """Called once per submodule by self.apply() above (see gpt.GPT._init_weights, which
        this is an identical copy of): small-std normal init for every Linear/Embedding weight,
        zero for biases. LayerNorm is left at its already-correct default (weight=1, bias=0) by
        simply not matching either isinstance branch."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, attention_mask=None):
        """idx: (B, T) integer token ids, padding positions filled with an arbitrary id (0) -
        see train_embed.py's _pad_batch. attention_mask: (B, T) bool, True = real token; if
        omitted, every position is treated as real.

        Returns: (B, n_embd) if proj is None, else (B, proj_dim) - one vector per input sequence,
        *not* L2-normalized (that happens in train_embed.py's info_nce_loss, not here - same
        "forward returns the raw thing, the loss function decides what to do with it" split
        gpt.GPT.forward uses: it returns raw logits and lets the caller's cross_entropy call
        normalize them into a distribution via softmax internally).
        """
        device = idx.device
        b, t = idx.size()
        if t > self.config.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.config.block_size}")
        if attention_mask is None:
            attention_mask = torch.ones(b, t, dtype=torch.bool, device=device)

        pos = torch.arange(0, t, dtype=torch.long, device=device)
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x, attention_mask=attention_mask)
        x = self.transformer.ln_f(x)

        # Mean pooling over non-padded positions only: multiply by the mask (zeroing out every
        # padded position's contribution) before summing over the time axis, then divide by how
        # many real positions each row actually had. clamp(min=1) is a pure guard against a
        # divide-by-zero for an all-padding row (shouldn't happen given the empty-text filtering
        # upstream, but costs nothing to make impossible rather than merely unlikely).
        mask = attention_mask.unsqueeze(-1).to(x.dtype)  # (B, T, 1), broadcasts against (B, T, C)
        summed = (x * mask).sum(dim=1)  # (B, C)
        counts = mask.sum(dim=1).clamp(min=1)  # (B, 1)
        pooled = summed / counts

        if self.proj is not None:
            pooled = self.proj(pooled)
        return pooled


# Two tiers to start - see models/sizing.py's PRESETS for the GPT equivalent this deliberately
# does not share a module with (that file's docstring ties PRESETS to mirroring the frontend's
# ArchConfig, a parity this encoder has no frontend presence to need yet). sizing.estimate_params
# / sizing.describe both already accept a plain kwargs dict as an alternative to a preset name
# string, so they work against this dict unmodified - no changes needed there.
#
# block_size is much smaller than the GPT presets' (64/96 vs. 256/384): GPT pretraining samples
# crops out of one long concatenated corpus, so a bigger block_size just means more context per
# crop; an encoder input is one card's "Name. Type line" or "Oracle text + rulings", which is
# almost always well under 64-96 characters at this project's character-level tokenization -
# longer texts get truncated (see train_embed.py's _pad_batch), not an error.
ENCODER_PRESETS = {
    "nano": dict(n_layer=4, n_head=4, n_embd=128, block_size=64, vocab_size=4096),
    "small": dict(n_layer=6, n_head=8, n_embd=256, block_size=96, vocab_size=8192),
}
