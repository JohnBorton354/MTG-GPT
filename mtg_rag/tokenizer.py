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
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # string-to-int
        self.itos = dict(enumerate(self.chars))  # int-to-string

    @property
    def vocab_size(self):
        return len(self.chars)

    @classmethod
    def from_text(cls, text):
        """sorted(set(text)) gives every distinct character in the corpus exactly once, in a
        deterministic order (set() alone has no guaranteed iteration order between runs/
        processes - sorting first is what makes the resulting id assignment reproducible)."""
        return cls(sorted(set(text)))

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d):
        return cls(d["chars"])

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
