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

FALKORDB_HOST = os.getenv("FALKORDB_HOST", "localhost")
FALKORDB_PORT = int(os.getenv("FALKORDB_PORT", "6379"))
# Three separate graphs, not one - see export_graph.py's module docstring for why each exists.
GRAPH_NAMES = {
    "rules": os.getenv("GRAPH_NAME_RULES", "mtg-graph-rules"),
    "cards": os.getenv("GRAPH_NAME_CARDS", "mtg-graph-cards"),
    "combined": os.getenv("GRAPH_NAME_COMBINED", "mtg-graph-combined"),
}

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))  # the model registry's on-disk storage
# Scryfall asks every client to send a descriptive User-Agent and an Accept header.
USER_AGENT = os.getenv("USER_AGENT", "mtg-rules-rag/0.1 (personal project)")

# The MTG mana/tap/loyalty symbol list (see ingest_symbology.py) - lora_base.py adds these as
# custom tokens to a public base model's tokenizer (PLAN.md Phase 2.5).
SYMBOLOGY_PATH = DATA_DIR / "symbology.json"

# Pause/resume snapshot cadence + retention (see train.py's save_resume_checkpoint /
# registry.py's prune_resume_checkpoints). LoRA checkpoints are adapter-sized, not
# full-model-sized, so they're cheap enough to checkpoint more often and keep more of.
SCRATCH_CHECKPOINT_EVERY = int(os.getenv("SCRATCH_CHECKPOINT_EVERY", "100"))
SCRATCH_KEEP_LAST = int(os.getenv("SCRATCH_KEEP_LAST", "3"))
LORA_CHECKPOINT_EVERY = int(os.getenv("LORA_CHECKPOINT_EVERY", "25"))
LORA_KEEP_LAST = int(os.getenv("LORA_KEEP_LAST", "5"))

RRF_K = 60  # standard reciprocal-rank-fusion constant
