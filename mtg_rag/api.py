"""FastAPI layer for the frontend.

Thin wrapper over `retrieve.py` / `deck.py` / `hints.py` — no new retrieval logic lives here.
The 3 lookup algorithms (card info, rule lookup, card rulings) call `Retriever` directly.
The router/classifier heuristic itself lives in `route.py`, shared with the terminal CLI
(`ask.py`/`cli.py`) so there's exactly one implementation, not two.

    uvicorn mtg_rag.api:app --reload --port 8000
"""
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import hints as H
from . import route
from . import train_service
from .retrieve import Retriever

app = FastAPI(title="MTG-GPT API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_retriever():
    """Built lazily so the API can boot even when Elasticsearch isn't up yet."""
    return Retriever()


def _retriever_or_503():
    try:
        return get_retriever()
    except Exception as exc:  # ES unreachable, index missing, etc.
        get_retriever.cache_clear()
        raise HTTPException(
            status_code=503,
            detail=f"Elasticsearch unavailable ({exc.__class__.__name__}): {exc}. "
                   "Run `docker compose up -d` and the ingest scripts in the README.",
        ) from exc


class ClassifyRequest(BaseModel):
    query: str


class ClassifyResponse(BaseModel):
    route: str
    scores: dict[str, float]
    hints: dict


def classify(query: str) -> ClassifyResponse:
    """Thin wrapper around route.classify (see route.py for the heuristic itself, and
    PLAN.md Phase 2 for the trained classifier that eventually replaces it)."""
    try:
        vocab = get_retriever().vocab
    except Exception:
        vocab = route.FALLBACK_VOCAB
    h = H.extract(query, vocab)
    purpose, scores = route.classify(query, h)
    return ClassifyResponse(route=purpose, scores=scores, hints=vars(h))


@app.post("/api/classify", response_model=ClassifyResponse)
def classify_endpoint(req: ClassifyRequest):
    return classify(req.query)


@app.get("/api/cards/search")
def search_cards(q: str, format: str | None = None, k: int = 8):
    r = _retriever_or_503()
    h = H.extract(q, r.vocab)
    if format:
        h.format = format
    exact = r.lookup_card(q)
    results = r.search_cards(q, h, k=k)
    return {"exact": exact, "results": results}


@app.get("/api/cards/{name}")
def get_card(name: str):
    r = _retriever_or_503()
    card = r.lookup_card(name)
    if card is None:
        raise HTTPException(status_code=404, detail=f"No card found matching '{name}'")
    return card


@app.get("/api/rules/search")
def search_rules(q: str, k: int = 8):
    r = _retriever_or_503()
    h = H.extract(q, r.vocab)
    return {"hints": vars(h), "results": r.search_rules(q, h, k=k)}


class TrainStartRequest(BaseModel):
    layers: list[dict]  # the full architecture payload - see models/gpt.py's GPTConfig docstring
    n_embd: int
    block_size: int
    source: str  # "mtg-rules" | "mtg-cards" | "both" - matches train.build_corpus(source=...)
    sample_size: int
    batch_size: int
    val_split: float
    epochs: int
    purpose: str | None = None
    tier: str | None = None  # display label only (e.g. "nano") when the caller happens to know one
    # Advanced, optional overrides for train.py's TrainConfig defaults (3e-4, 20, 0.1, 1.0) -
    # omitting any of them means the backend just uses its own default.
    lr: float | None = None
    warmup_steps: int | None = None
    weight_decay: float | None = None
    grad_clip: float | None = None


class TrainStartResponse(BaseModel):
    run_id: str


class TrainStatusResponse(BaseModel):
    status: str
    points: list[dict]
    samples: list[dict]
    layer_stats: list[float] | None = None
    error: str | None = None


@app.post("/api/train/start", response_model=TrainStartResponse)
def start_training(req: TrainStartRequest):
    try:
        run_id = train_service.start_run(
            layers=req.layers, n_embd=req.n_embd, block_size=req.block_size,
            source=req.source, sample_size=req.sample_size,
            batch_size=req.batch_size, val_split=req.val_split, epochs=req.epochs,
            purpose=req.purpose, tier=req.tier,
            lr=req.lr, warmup_steps=req.warmup_steps, weight_decay=req.weight_decay, grad_clip=req.grad_clip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TrainStartResponse(run_id=run_id)


@app.get("/api/train/{run_id}", response_model=TrainStatusResponse)
def training_status(run_id: str):
    status = train_service.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"no training run {run_id!r}")
    meta = status["meta"]
    return TrainStatusResponse(
        status=meta.get("status", "unknown"), points=status["points"], samples=status["samples"],
        layer_stats=status["layer_stats"], error=meta.get("error"),
    )


@app.post("/api/train/{run_id}/stop")
def stop_training(run_id: str):
    return {"stopped": train_service.stop_run(run_id)}
