"""Central settings. Override any of these with environment variables."""
import os
from pathlib import Path

ES_URL = os.getenv("ES_URL", "http://localhost:9200")
RULES_INDEX = os.getenv("RULES_INDEX", "mtg-rules")
CARDS_INDEX = os.getenv("CARDS_INDEX", "mtg-cards")

# Small, fast, strong retrieval model (384 dims). Swap for bge-base (768) if you have a GPU.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIMS = int(os.getenv("EMBED_DIMS", "384"))
# bge v1.5 models expect this instruction on queries (not on documents).
QUERY_PREFIX = os.getenv(
    "QUERY_PREFIX", "Represent this sentence for searching relevant passages: "
)

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))  # the model registry's on-disk storage
# Scryfall asks every client to send a descriptive User-Agent and an Accept header.
USER_AGENT = os.getenv("USER_AGENT", "mtg-rules-rag/0.1 (personal project)")

RRF_K = 60  # standard reciprocal-rank-fusion constant
