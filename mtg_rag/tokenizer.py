"""A minimal character-level tokenizer for the from-scratch GPT in models/gpt.py.

Deliberately not a BPE/subword tokenizer (what every real LLM actually uses) - that's a
separate skill from "understand a transformer's training loop," and would be its own chunk of
from-scratch work (merge-rule learning, a trained vocab) for a project whose PyTorch/CUDA
learning goals (see CLAUDE.md) are about the model and the training mechanics, not tokenizer
design. Character-level is the simplest tokenizer that is still *real*: every character in the
training corpus becomes exactly one id, with no external vocabulary file or pretrained
assets - it's also what Karpathy's own minimal nanoGPT example uses for exactly this reason.
The tradeoff is sequences get long (one token per character instead of per word-piece), which
is fine at this project's intentionally small scale (1M-50M params, see models/sizing.py) and
would stop being fine before you got anywhere near a production-sized model.

No torch import here on purpose, same boundary models/__init__.py draws for architectures:
this is pure Python string<->int mapping, nothing about it needs a tensor library, which also
means it's trivially unit-testable without torch installed.
"""
import json
from pathlib import Path


class CharTokenizer:
    """The string<->int mapping itself: a fixed, ordered alphabet of characters, plus the two
    lookup tables (stoi/itos) that convert between a character and its integer id in either
    direction. Build one with from_text (learn the alphabet from a corpus) or load (restore a
    previously-saved one - see train.get_or_build_tokenizer for why a run reuses a saved
    tokenizer rather than rebuilding fresh every time), then use encode/decode to move between
    raw text and the integer id sequences GPT.forward/Encoder.forward actually consume.

    Usage:
        tok = CharTokenizer.from_text(corpus_text)   # or CharTokenizer.load(path)
        ids = tok.encode("Sol Ring")                  # -> list[int], one id per character
        text = tok.decode(ids)                         # -> "Sol Ring", the exact round trip
        tok.save(path)                                 # -> writes {"chars": [...]} as JSON
    """

    def __init__(self, chars):
        """chars: the ordered alphabet (one entry per distinct character); id i is always
        chars[i], so this list's order IS the id assignment - constructing two CharTokenizers
        from the same chars in the same order always agrees on every id."""
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # string-to-int
        self.itos = dict(enumerate(self.chars))  # int-to-string

    @property
    def vocab_size(self):
        """How many distinct characters this tokenizer knows - the value GPTConfig.vocab_size
        / EncoderConfig.vocab_size get set to, since every id this tokenizer ever produces must
        fit inside the model's embedding table."""
        return len(self.chars)

    @classmethod
    def from_text(cls, text):
        """sorted(set(text)) gives every distinct character in the corpus exactly once, in a
        deterministic order (set() alone has no guaranteed iteration order between runs/
        processes - sorting first is what makes the resulting id assignment reproducible)."""
        return cls(sorted(set(text)))

    def encode(self, text):
        """Text -> list[int], one id per character via the stoi lookup. Raises KeyError on any
        character not in this tokenizer's alphabet - there is no "unknown token" fallback, since
        from_text's alphabet is built from the exact same corpus this will later be asked to
        encode; see train.get_or_build_tokenizer for how a growing corpus (e.g. newly-ingested
        cards introducing a new character) triggers a rebuild instead of silently erroring here."""
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        """list[int] -> text, the exact inverse of encode via the itos lookup."""
        return "".join(self.itos[i] for i in ids)

    def to_dict(self):
        """Plain-JSON-serializable form - just the ordered alphabet; stoi/itos are rebuilt from
        it on load rather than also being serialized, since they're entirely derived from chars."""
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d):
        """The inverse of to_dict: rebuilds a CharTokenizer (and therefore its stoi/itos) from
        a previously-serialized {"chars": [...]} mapping."""
        return cls(d["chars"])

    def save(self, path):
        """Writes this tokenizer's alphabet to path as JSON (see to_dict) - what
        train.get_or_build_tokenizer calls after building or rebuilding one, so the next run
        can load() the exact same character-to-id mapping instead of risking a different one."""
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Reads back a tokenizer previously written by save()."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
