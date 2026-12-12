"""Sentence-transformer embeddings (normalized, so cosine == dot product)."""
from functools import lru_cache

from .config import EMBED_MODEL, QUERY_PREFIX


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


def embed_docs(texts, batch_size=64):
    return (
        _model()
        .encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        .tolist()
    )


def embed_query(query):
    return _model().encode([QUERY_PREFIX + query], normalize_embeddings=True)[0].tolist()
