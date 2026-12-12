"""A decoder-only transformer (nanoGPT-style), sized to land in 1M-50M params.

GPTConfig is the same shape the frontend's ArchConfig designs (n_layer/n_head/n_embd/
block_size/vocab_size) - this is the class that translates that design into the actual
PyTorch nn.Module graph: embedding tables, a stack of attention+MLP blocks, and the output
head, wired together in forward(). Causal self-attention masks each token to attend only to
positions <= itself, since the model generates one token at a time; this is the opposite of
the bidirectional encoder planned for the embedding model (Phase 5), which attends over the
whole input because it only ever produces one pooled vector, never generates token-by-token.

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
    """Plain dataclass, not an nn.Module - it carries no tensors, just the integers that
    describe the architecture's shape, so it can be freely copied/serialized to JSON
    (registry.py writes one of these verbatim as a run's arch.json) before any PyTorch
    object exists."""

    vocab_size: int
    block_size: int  # max sequence length the positional embedding table supports
    n_layer: int  # number of stacked transformer Blocks
    n_head: int  # number of attention heads per Block
    n_embd: int  # embedding width (== "C" in shape comments below)
    dropout: float = 0.0
    bias: bool = False  # nanoGPT finding: no Linear/LayerNorm biases trains just as well, fewer params

    def __post_init__(self):
        # dataclasses run __post_init__ right after the generated __init__ assigns all the
        # fields above, so this is the right place for cross-field validation.
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")


class LayerNorm(nn.Module):
    """nn.LayerNorm doesn't support bias=None; this does, so GPTConfig.bias=False actually
    removes the bias parameters instead of just zeroing them.

    Layer norm itself: for each token's embedding vector independently (not across the batch,
    not across time - that's what makes it "layer" norm rather than "batch" norm), subtract
    the mean and divide by the standard deviation across the C channels, then apply a learned
    per-channel scale (weight) and shift (bias). This keeps activations in a stable range as
    they flow through many stacked blocks, which is what makes deep transformers trainable.
    """

    def __init__(self, ndim, bias):
        super().__init__()  # mandatory first line in any nn.Module subclass's __init__: it
        # sets up the internal bookkeeping (parameter/submodule registries) that everything
        # below depends on. Skipping this is a common beginner bug that fails silently at
        # first and then confusingly later (e.g. .to(device) won't move these tensors).

        # nn.Parameter wraps a plain tensor so PyTorch tracks it specially: it shows up in
        # self.parameters() (what optimizers update), gets moved by .to(device)/.cuda(), and
        # is included in state_dict() for saving/loading checkpoints. A bare `torch.ones(ndim)`
        # assigned to self.weight would just be inert data - none of that machinery would apply.
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        # F.layer_norm is the *functional* counterpart to the nn.LayerNorm module: same math,
        # but called as a plain function with the weight/bias passed in explicitly rather than
        # stored on a module object. Used here instead of nn.LayerNorm purely because
        # nn.LayerNorm's constructor doesn't accept bias=None - the actual normalization math
        # is identical. self.weight.shape is the "normalized_shape" arg: which trailing
        # dimensions of x to normalize over (here, just the last one, size ndim == n_embd).
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention: at each position, look back at all earlier positions
    (and itself) and compute a weighted average of their value vectors, where the weights come
    from how well that position's "query" matches each earlier position's "key"."""

    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # One nn.Linear projecting to 3*n_embd computes the query, key, and value projections
        # for every head in a single matrix multiply (one big matmul is more GPU-efficient than
        # three smaller ones issued separately); they get split back apart in forward() below.
        # nn.Linear(in, out) itself is just y = x @ W.T + b, with W shape (out, in) - a single
        # learned affine transform; "bias=config.bias" means these particular Linears have no
        # additive bias term when the project-wide bias=False setting is in effect.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)  # q, k, v in one matmul
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # nn.Dropout randomly zeroes elements with probability p during training (and rescales
        # the survivors by 1/(1-p) so the expected sum is unchanged - "inverted dropout"). It's
        # a no-op during eval(): every nn.Module has a self.training flag, flipped by calling
        # .train()/.eval() on the whole model, and Dropout/BatchNorm are the layers that
        # actually behave differently depending on it.
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        # torch's fused kernel is both faster and more memory-efficient than materializing the
        # full (T, T) attention matrix; fall back to the explicit version when unavailable.
        # hasattr() feature-detects the function rather than checking a version string, since
        # scaled_dot_product_attention was added in a specific torch release.
        self.flash = hasattr(F, "scaled_dot_product_attention")
        if not self.flash:
            # register_buffer stores a tensor as part of the module's state - moved by
            # .to(device), saved/loaded with state_dict() - WITHOUT making it a trainable
            # parameter (no gradient, never touched by an optimizer). A causal mask is exactly
            # this: fixed data the forward pass needs, not something to learn. Contrast with
            # nn.Parameter above, which is state that *does* get gradients.
            # torch.tril zeroes out everything above the main diagonal of a ones matrix, giving
            # a lower-triangular matrix: mask[i, j] == 1 iff j <= i, i.e. "position i may attend
            # to position j". .view(1, 1, T, T) adds two singleton dims so this one mask
            # broadcasts across every batch element and every head without copying it.
            mask = torch.tril(torch.ones(config.block_size, config.block_size))
            self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()  # x: (batch, sequence length, embedding width)
        # self.c_attn(x) -> (B, T, 3C). .split(self.n_embd, dim=2) cuts that last dimension into
        # three (B, T, C) chunks - the q, k, v this one big projection was computing together.
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        head_dim = C // self.n_head
        # Reshape each of (B, T, C) into (B, T, n_head, head_dim) - splitting the embedding
        # width into n_head independent slices - then .transpose(1, 2) swaps the T and n_head
        # axes to get (B, n_head, T, head_dim). That ordering puts (T, head_dim) as the last two
        # dims, which is exactly the shape the batched matmul below needs: torch.matmul (and the
        # @ operator) treats any leading dimensions as batch dimensions and multiplies the
        # trailing two as ordinary 2D matrices, per batch element, automatically - so this one
        # q @ k.T line is really running B*n_head independent small matrix multiplies at once.
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        if self.flash:
            # F.scaled_dot_product_attention does the entire block below - the matmul, the
            # scaling, the causal mask, the softmax, the dropout, the second matmul - in one
            # fused, fused-into-one-kernel call. is_causal=True tells it to apply exactly the
            # same triangular masking as the manual causal_mask path, without ever materializing
            # the full (B, n_head, T, T) score matrix in memory, which is where the memory and
            # speed win comes from at longer sequence lengths. dropout_p is only applied when
            # self.training is True (see the Dropout note above) - at eval/generation time it's
            # forced to 0.0 explicitly here regardless of the configured rate.
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
            )
        else:
            # The explicit (non-fused) version, spelled out so the fused kernel above isn't a
            # black box: q @ k.transpose(-2, -1) is (B, n_head, T, head_dim) @ (B, n_head,
            # head_dim, T) -> (B, n_head, T, T), the raw "how much does query i resemble key j"
            # dot-product scores. Dividing by sqrt(head_dim) ("scaled" dot-product attention) is
            # the stabilizer from the original Transformer paper: without it, dot products over
            # a wide head_dim grow large, pushing softmax into a near-one-hot regime with tiny
            # gradients, before the model has had any chance to learn useful queries/keys.
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
            # masked_fill writes -inf wherever causal_mask == 0 (i.e. "future" positions j > i),
            # leaving everything else untouched. [:, :, :T, :T] slices the precomputed
            # block_size x block_size buffer down to this call's actual sequence length T.
            att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            # softmax(dim=-1) turns each row of scores into a probability distribution over the
            # positions it's allowed to attend to; exp(-inf) == 0, so the masked-out future
            # positions get exactly zero weight, never a tiny nonzero leak.
            att = self.attn_dropout(F.softmax(att, dim=-1))
            # (B, n_head, T, T) @ (B, n_head, T, head_dim) -> (B, n_head, T, head_dim): each
            # position's output is now a weighted average of every value vector it attended to.
            y = att @ v

        # Undo the earlier reshape: transpose n_head and T back, then .view merges (n_head,
        # head_dim) back into one C-sized dimension - concatenating every head's output side by
        # side, exactly as described in "Attention Is All You Need". .contiguous() is required
        # here because .transpose() returns a *view* with a non-standard memory layout (it only
        # changes how strides are interpreted, not the underlying storage); .view() demands
        # contiguous memory, so without this call PyTorch would raise a RuntimeError.
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # concat heads back into one vector
        # c_proj mixes information across the now-concatenated heads (each head only saw its own
        # slice up to this point); resid_dropout is applied to what gets added back into the
        # residual stream in Block.forward, not to attention's internal weights.
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    """The "feedforward" half of a transformer block: expand to 4x width, nonlinearity,
    project back down. Unlike attention, this operates on each position independently - no
    mixing across time here, which is why Block below needs both sub-layers."""

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        # GELU (Gaussian Error Linear Unit): a smooth approximation to "turn off negative
        # inputs" (like ReLU) that, unlike ReLU, has a continuous derivative everywhere -
        # GPT-2/BERT's activation of choice. nn.GELU() has no learnable parameters; it's a pure
        # elementwise function, so it could equally be called as F.gelu(x) with no module at all
        # - it's wrapped as a module here only so it shows up in order when printing the model.
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer block: attention (mixes information across positions) then MLP (mixes
    information across channels at each position), each wrapped in a pre-norm + residual add."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        # "Pre-norm residual": normalize *before* the sub-layer, then add the sub-layer's
        # output back onto the un-normalized input (x = x + f(norm(x)), not x = norm(x + f(x))).
        # The `x +` part is the actual residual/skip connection - it gives gradients a direct,
        # unimpeded path backward through every block during backprop (autograd can route a
        # gradient straight through a `+` to both of its inputs unchanged), which is what makes
        # networks with many stacked blocks trainable at all; without it, gradients would have
        # to flow through every LayerNorm/attention/MLP in sequence and tend to vanish.
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # nn.ModuleDict is a dict that *also* registers every value as a submodule - PyTorch
        # walks it when collecting .parameters(), when doing .to(device), when saving
        # state_dict(), etc. A plain Python dict of modules would be invisible to all of that:
        # its contents would just be silently un-trained, un-moved dead weight. Same story for
        # nn.ModuleList just below vs. a plain Python list.
        self.transformer = nn.ModuleDict(
            dict(
                # nn.Embedding(num_embeddings, dim) is a learned lookup table of shape
                # (num_embeddings, dim): indexing it with integer token ids returns the
                # corresponding rows, and because it's implemented as a differentiable gather
                # (not a literal one-hot matmul, though mathematically equivalent), gradients
                # flow back into exactly the rows that were looked up.
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embedding
                wpe=nn.Embedding(config.block_size, config.n_embd),  # positional embedding
                drop=nn.Dropout(config.dropout),
                # nn.ModuleList(...) with a generator expression builds n_layer independently-
                # initialized Block instances; "independently" matters - each has its own
                # weights, this isn't the same Block applied n_layer times.
                h=nn.ModuleList(Block(config) for _ in range(config.n_layer)),
                ln_f=LayerNorm(config.n_embd, config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: this doesn't copy wte's weight into lm_head, it makes both attributes
        # point at the exact same nn.Parameter tensor object. Any gradient computed via either
        # usage (looking a token up in wte, or projecting to vocab logits via lm_head)
        # accumulates into that one shared tensor. Justified both by a known quality
        # improvement (Press & Wolf 2016) and, for this project's tight parameter budget, by
        # halving the cost of the single largest pair of tensors in a small model
        # (vocab_size * n_embd each).
        self.transformer.wte.weight = self.lm_head.weight  # weight tying: halves the embedding cost

        # self.apply(fn) recurses into every submodule (depth-first) and calls fn(module) on
        # each one - the standard PyTorch pattern for a custom initialization scheme, since it
        # reaches every nn.Linear/nn.Embedding in the whole tree (including inside each Block)
        # without this class needing to know how deep that tree is.
        self.apply(self._init_weights)
        # GPT-2 trick: scale down c_proj's init further per layer, since each block adds a
        # residual on top of all previous ones - without this, activation variance grows with depth.
        # self.named_parameters() yields (name, Parameter) pairs where name is a dotted path
        # through the module tree (e.g. "transformer.h.3.attn.c_proj.weight") - this is how a
        # targeted re-init can find "every c_proj weight, in any block" without the GPT class
        # holding direct references to each Block's internals.
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                # nn.init.normal_ ends in an underscore, PyTorch's convention for an in-place
                # operation (mutates p's data directly and returns it, rather than returning a
                # new tensor) - appropriate here since we're overwriting the default init
                # _init_weights already applied a moment ago via self.apply().
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        # Called once per submodule by self.apply() above. isinstance checks let one function
        # apply different schemes to different layer types; LayerNorm is left at its
        # already-correct default (weight=1, bias=0) by simply not matching either branch.
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding=True):
        """Exact parameter count. non_embedding=True (the usual way these are reported)
        excludes the positional embedding, since the token embedding is tied to lm_head and
        so already counts as "the output layer" rather than pure input lookup."""
        # self.parameters() recurses through every registered submodule (thanks to
        # ModuleDict/ModuleList above actually registering their contents) and yields every
        # nn.Parameter in the model, tied weights included only once since it's one object
        # referenced twice, not two separate parameters. p.numel() is the element count of a
        # single tensor (product of its shape), independent of dtype.
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(self, idx, targets=None):
        # idx: (B, T) integer token ids. Every tensor carries a .device attribute (cpu, cuda:0,
        # ...); reading it off the input here - rather than hardcoding "cpu" or relying on some
        # global default - is what lets this same forward() run unmodified whether the whole
        # model and batch were moved to a GPU or not.
        device = idx.device
        b, t = idx.size()
        if t > self.config.block_size:
            raise ValueError(f"sequence length {t} exceeds block_size {self.config.block_size}")
        # New tensors created from scratch (torch.arange, torch.zeros, torch.randn, ...) default
        # to CPU regardless of where the rest of the model lives - device placement is never
        # inferred automatically in PyTorch, which is why device=device is passed explicitly
        # here. Forgetting it is one of the most common "works on CPU, crashes on GPU with a
        # device-mismatch error" bugs.
        pos = torch.arange(0, t, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)  # (B, T, C): what each token is
        pos_emb = self.transformer.wpe(pos)  # (T, C): where each position is
        # tok_emb + pos_emb: (B, T, C) + (T, C) relies on broadcasting - PyTorch implicitly
        # treats the missing leading batch dimension on pos_emb as size 1 and repeats it across
        # all B batch elements, without actually allocating B copies in memory.
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size): a score per possible next token, per position

        loss = None
        if targets is not None:
            # F.cross_entropy expects (N, num_classes) predictions and (N,) integer labels, so
            # the (B, T, vocab_size) logits and (B, T) targets both get flattened with .view()
            # to merge batch and time into one dimension of B*T independent predictions - cross
            # entropy itself doesn't care that those B*T positions came from a sequence at all.
            # It internally does log_softmax + negative-log-likelihood in one numerically
            # stable op rather than chaining F.softmax then F.nll_loss separately.
            # ignore_index=-100 is the SFT loss mask: positions set to -100 (the prompt span)
            # contribute no gradient, so the model is only graded on generating the answer.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressive sampling: repeatedly predict the next token and append it.

        @torch.no_grad() disables autograd's bookkeeping (building the computation graph that
        .backward() would later walk) for this entire function. Generation never calls
        .backward(), so that bookkeeping would be pure waste - extra memory held for gradients
        that are never computed, for potentially many sequential forward passes in this loop.
        """
        for _ in range(max_new_tokens):
            # Once the running sequence is longer than block_size, the positional embedding
            # table (sized exactly block_size) has no entry for later positions - so only the
            # most recent block_size tokens are fed in, a sliding context window.
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)  # calling self(...) invokes forward() via nn.Module.__call__
            # Only the *last* position's logits predict the next token; dividing by temperature
            # before softmax sharpens (temperature < 1) or flattens (temperature > 1) the
            # resulting distribution - higher temperature means more randomness in sampling.
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                # torch.topk returns the k largest values (and their indices, unused here) per
                # row. v[:, [-1]] (note the list, not a bare -1) keeps the result 2D - shape
                # (B, 1) instead of (B,) - so it broadcasts correctly against the full (B,
                # vocab_size) logits in the comparison below. Anything below the k-th largest
                # value gets set to -inf, so softmax assigns it exactly zero probability: this is
                # "top-k filtering," restricting sampling to only the k most likely next tokens.
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)  # (B, vocab_size) probability distribution per sequence
            # torch.multinomial draws num_samples indices per row according to that row's
            # probabilities - this is the actual "randomness" in generation; argmax would
            # instead always pick the single most likely token (greedy decoding).
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # torch.cat appends the new token onto the running sequence along dim=1 (the time
            # axis), so next loop iteration's forward() sees it as part of the context.
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
