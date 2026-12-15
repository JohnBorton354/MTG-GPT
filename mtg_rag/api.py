"""FastAPI layer for the frontend.

Thin wrapper over `retrieve.py` / `deck.py` / `hints.py` — no new retrieval logic lives here.
The 3 lookup algorithms (card info, rule lookup, card rulings) call `Retriever` directly.
The router/classifier heuristic itself lives in `route.py`, shared with the terminal CLI
(`ask.py`/`cli.py`) so there's exactly one implementation, not two.

    uvicorn mtg_rag.api:app --reload --port 8000
"""
import re
from functools import lru_cache

from falkordb import Edge, Node
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import datapools
from . import graph as G
from . import hints as H
from . import ingest_symbology
from . import registry, route, train_sft
from . import dpo_service, lora_service, sft_service, train_service
from .config import CARDS_INDEX, GRAPH_NAMES, RULES_INDEX
from .lora_base import BASE_MODEL_IDS
from .lora_train import LORA_PURPOSES
from .retrieve import NO_VEC, Retriever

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


@lru_cache
def get_falkor(which: str):
    """Built lazily, mirroring get_retriever() - the Graph tabs should 503 with a clear message
    rather than fail the whole API boot when FalkorDB isn't up yet. Cached per graph name
    ("rules"/"cards"/"combined") since each is a distinct FalkorDB graph handle."""
    return G.get_graph(which)


def _falkor_or_503(which: str):
    if which not in GRAPH_NAMES:
        raise HTTPException(status_code=400, detail=f"graph must be one of {sorted(GRAPH_NAMES)}, got {which!r}")
    try:
        return get_falkor(which)
    except Exception as exc:  # FalkorDB unreachable, etc.
        get_falkor.cache_clear()
        raise HTTPException(
            status_code=503,
            detail=f"FalkorDB unavailable ({exc.__class__.__name__}): {exc}. "
                   f"Run `docker compose up -d` and `python -m mtg_rag export-graph --recreate --graph {which}`.",
        ) from exc


def _serialize_node(node):
    return {"id": node.id, "labels": node.labels, "properties": node.properties}


def _serialize_edge(edge):
    return {"id": edge.id, "type": edge.relation, "source": edge.src_node, "target": edge.dest_node}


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


CARD_FACET_FIELDS = {
    "supertypes": "card_supertypes",
    "types": "card_types",
    "subtypes": "card_subtypes",
    "keywords": "keywords",
    "colors": "colors",
    "formats": "legal_formats",
    "rarity": "rarity",
    "set": "set",
}
CARD_FACET_AGG_SIZE = {
    "supertypes": 10, "types": 30, "subtypes": 60, "keywords": 40,
    "colors": 10, "formats": 30, "rarity": 10, "set": 25,
}


SORT_OPTIONS = {
    "name_asc": [{"name.raw": "asc"}],
    "name_desc": [{"name.raw": "desc"}],
    "cmc_asc": [{"cmc": "asc"}],
    "cmc_desc": [{"cmc": "desc"}],
    "relevance": ["_score"],
}


@app.get("/api/cards/browse")
def browse_cards(
    q: str | None = None,
    supertypes: list[str] = Query(default=[]),
    types: list[str] = Query(default=[]),
    subtypes: list[str] = Query(default=[]),
    keywords: list[str] = Query(default=[]),
    colors: list[str] = Query(default=[]),
    formats: list[str] = Query(default=[]),
    rarity: list[str] = Query(default=[]),
    card_set: list[str] = Query(default=[], alias="set"),  # Python name avoids shadowing the builtin `set`
    exclude_supertypes: list[str] = Query(default=[]),
    exclude_types: list[str] = Query(default=[]),
    exclude_subtypes: list[str] = Query(default=[]),
    exclude_keywords: list[str] = Query(default=[]),
    exclude_colors: list[str] = Query(default=[]),
    exclude_formats: list[str] = Query(default=[]),
    exclude_rarity: list[str] = Query(default=[]),
    exclude_set: list[str] = Query(default=[]),
    name_contains: list[str] = Query(default=[]),
    name_excludes: list[str] = Query(default=[]),
    text_contains: list[str] = Query(default=[]),
    text_excludes: list[str] = Query(default=[]),
    sort: str = "name_asc",
    page: int = 1,
    page_size: int = 24,
):
    """Faceted, paginated card browsing - no kNN here (plain filter+match; semantic testing
    lives in /api/retrieve/explain, not this catalog view). Facet counts are computed on the
    fully-filtered (include AND exclude applied) result, not per-facet-excluding-itself (the
    fuller "multi-select facets" pattern) - a deliberate simplification: selecting a value
    narrows that facet's own other options down too, which is fine at this project's scale and
    worth one sentence in the UI rather than a more complex aggregation per facet.

    name_contains/text_contains (and their _excludes counterparts) are the name/oracle-text
    search, restyled as the same kind of removable filter chip every other facet already uses
    instead of a separate free-text search box - each entry is one match_phrase clause, ANDed
    with everything else.

    Registered BEFORE /api/cards/{name} below - Starlette matches routes in registration order,
    and /api/cards/{name} would otherwise swallow a literal request for /api/cards/browse by
    treating "browse" as a card name to look up."""
    if sort not in SORT_OPTIONS:
        raise HTTPException(status_code=400, detail=f"sort must be one of {sorted(SORT_OPTIONS)}, got {sort!r}")
    r = _retriever_or_503()
    selected = {
        "supertypes": supertypes, "types": types, "subtypes": subtypes, "keywords": keywords,
        "colors": colors, "formats": formats, "rarity": rarity, "set": card_set,
    }
    excluded = {
        "supertypes": exclude_supertypes, "types": exclude_types, "subtypes": exclude_subtypes,
        "keywords": exclude_keywords, "colors": exclude_colors, "formats": exclude_formats,
        "rarity": exclude_rarity, "set": exclude_set,
    }
    filters = [{"terms": {CARD_FACET_FIELDS[name]: values}} for name, values in selected.items() if values]
    excludes = [{"terms": {CARD_FACET_FIELDS[name]: values}} for name, values in excluded.items() if values]
    must = [{"multi_match": {"query": q, "fields": ["name^2", "oracle_text"]}}] if q else []
    must += [{"match_phrase": {"name": term}} for term in name_contains]
    must += [{"match_phrase": {"oracle_text": term}} for term in text_contains]
    excludes += [{"match_phrase": {"name": term}} for term in name_excludes]
    excludes += [{"match_phrase": {"oracle_text": term}} for term in text_excludes]
    query = {"bool": {"must": must, "filter": filters, "must_not": excludes}} if (must or filters or excludes) else {"match_all": {}}
    aggs = {name: {"terms": {"field": field, "size": CARD_FACET_AGG_SIZE[name]}} for name, field in CARD_FACET_FIELDS.items()}
    # Set codes ("dmu") aren't human-readable on their own - attach each bucket's full set name
    # via a size-1 sub-agg so the frontend can show "Dominaria United (DMU)" instead.
    aggs["set"]["aggs"] = {"name": {"terms": {"field": "set_name", "size": 1}}}
    res = r.es.search(
        index=CARDS_INDEX, query=query, from_=max(0, (page - 1) * page_size), size=page_size,
        sort=SORT_OPTIONS[sort], source_excludes=NO_VEC, aggs=aggs,
    )
    facets = {}
    for name in CARD_FACET_FIELDS:
        buckets = []
        for b in res["aggregations"][name]["buckets"]:
            entry = {"value": b["key"], "count": b["doc_count"]}
            if name == "set":
                name_buckets = b.get("name", {}).get("buckets", [])
                set_name = name_buckets[0]["key"] if name_buckets else None
                entry["label"] = f"{set_name} ({b['key'].upper()})" if set_name else b["key"].upper()
            buckets.append(entry)
        facets[name] = buckets
    return {
        "total": res["hits"]["total"]["value"],
        "page": page,
        "page_size": page_size,
        "results": [h["_source"] for h in res["hits"]["hits"]],
        "facets": facets,
    }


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


@app.get("/api/retrieve/explain")
def retrieve_explain(q: str, scope: str = "all"):
    """The Data tab's Query inspector: one call surfaces the router's decision plus the raw
    BM25-only / kNN-only / RRF-fused hit lists for both indices, so you can see directly whether
    a query's kNN pass (the embedding model) actually ranks the right doc, independent of BM25.

    scope: "all" (default) | "rules" | "cards" - skips the index you don't care about instead of
    always paying for both (two live ES round-trips each) when you only want one."""
    if scope not in ("all", "rules", "cards"):
        raise HTTPException(status_code=400, detail=f"scope must be 'all', 'rules', or 'cards', got {scope!r}")
    r = _retriever_or_503()
    h = H.extract(q, r.vocab)
    purpose, scores = route.classify(q, h)
    empty = {"bm25": [], "knn": [], "fused": []}
    return {
        "hints": vars(h),
        "route": {"purpose": purpose, "scores": scores},
        "rules": r.explain_rules(q, h) if scope in ("all", "rules") else empty,
        "cards": r.explain_cards(q, h) if scope in ("all", "cards") else empty,
    }


@app.get("/api/rules/tree")
def rules_tree():
    """Chapter -> section tree for the Data tab's Rules browser, computed fresh from a terms
    aggregation each call (9 chapters, <=9 sections deep in this corpus - cheap enough that
    there's no need to precompute/cache it anywhere)."""
    r = _retriever_or_503()
    res = r.es.search(
        index=RULES_INDEX, size=0, query={"term": {"kind": "rule"}},
        aggs={
            "chapters": {
                "terms": {"field": "chapter", "size": 20, "order": {"_key": "asc"}},
                "aggs": {"sections": {"terms": {"field": "section.raw", "size": 100, "order": {"_key": "asc"}}}},
            }
        },
    )
    chapters = []
    for cb in res["aggregations"]["chapters"]["buckets"]:
        sections = []
        for sb in cb["sections"]["buckets"]:
            sec_id, _, title = sb["key"].partition(". ")
            sections.append({"id": sec_id, "title": title, "count": sb["doc_count"]})
        chapters.append({"chapter": cb["key"], "count": cb["doc_count"], "sections": sections})
    return {"chapters": chapters}


RULE_KEY_RE = re.compile(r"(\d+)\.(\d+)([a-z]?)")


def _rule_sort_key(rule_id):
    """Numeric-aware sort key: string-sorting rule_id directly would put "702.2" after "702.19"
    (lexicographic '1' < '2' at the first differing character), which is numerically backwards."""
    m = RULE_KEY_RE.match(rule_id or "")
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (0, 0, "")


@app.get("/api/rules/section/{section_id}")
def rules_section(section_id: str):
    """Every rule/subrule in one section, correctly ordered - the "thoroughly look through"
    view: untruncated, not a search result capped to a handful of top matches."""
    r = _retriever_or_503()
    hits = r.es.search(
        index=RULES_INDEX, size=200, source_excludes=NO_VEC,
        query={"term": {"section_id": section_id}},
    )["hits"]["hits"]
    rules = sorted((h["_source"] for h in hits), key=lambda d: _rule_sort_key(d.get("rule_id")))
    return {
        "section_id": section_id,
        "section": rules[0]["section"] if rules else None,
        "chapter": rules[0]["chapter"] if rules else None,
        "rules": rules,
    }


@app.get("/api/rules/glossary")
def rules_glossary():
    """All glossary entries (744 at last count - small enough to return in one response),
    alphabetical by title."""
    r = _retriever_or_503()
    hits = r.es.search(
        index=RULES_INDEX, size=1000, source_excludes=NO_VEC,
        query={"term": {"kind": "glossary"}}, sort=[{"title.raw": "asc"}],
    )["hits"]["hits"]
    return {"entries": [h["_source"] for h in hits]}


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


@app.post("/api/train/{run_id}/pause")
def pause_training(run_id: str):
    return {"paused": train_service.pause_run(run_id)}


@app.post("/api/train/{run_id}/resume")
def resume_training(run_id: str):
    try:
        new_run_id = train_service.resume_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"run_id": new_run_id}


class DpoStartRequest(BaseModel):
    parent_run_id: str  # a completed gen-pretrain run's id - see train_dpo.run_dpo's docstring
    source: str  # "mtg-rules" | "mtg-cards" | "both" - matches train_dpo.build_dpo_examples(source=...)
    sample_size: int
    batch_size: int
    val_split: float
    max_steps: int
    beta: float
    device: str = "auto"
    # Advanced, optional overrides for train_dpo.py's DpoTrainConfig defaults - omitting any of
    # them means the backend just uses its own default.
    lr: float | None = None
    warmup_steps: int | None = None
    grad_clip: float | None = None


class DpoStartResponse(BaseModel):
    run_id: str


class DpoStatusResponse(BaseModel):
    status: str
    points: list[dict]
    parent_run_id: str | None = None
    beta: float | None = None
    error: str | None = None


@app.post("/api/dpo/start", response_model=DpoStartResponse)
def start_dpo(req: DpoStartRequest):
    try:
        run_id = dpo_service.start_run(
            parent_run_id=req.parent_run_id, source=req.source, sample_size=req.sample_size,
            batch_size=req.batch_size, val_split=req.val_split, max_steps=req.max_steps,
            beta=req.beta, device=req.device,
            lr=req.lr, warmup_steps=req.warmup_steps, grad_clip=req.grad_clip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DpoStartResponse(run_id=run_id)


@app.get("/api/dpo/{run_id}", response_model=DpoStatusResponse)
def dpo_status(run_id: str):
    status = dpo_service.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"no DPO run {run_id!r}")
    meta = status["meta"]
    return DpoStatusResponse(
        status=meta.get("status", "unknown"), points=status["points"],
        parent_run_id=meta.get("parent_run_id"), beta=meta.get("beta"), error=meta.get("error"),
    )


@app.post("/api/dpo/{run_id}/stop")
def stop_dpo(run_id: str):
    return {"stopped": dpo_service.stop_run(run_id)}


@app.get("/api/runs")
def list_runs(kind: str | None = None, purpose: str | None = None):
    """Generic run listing - nothing exposed this before (every run-kind endpoint above only
    ever fetches one run by id), which both DPO's eventual frontend wiring and the new card-
    generation tab need: a way to find "which gen-pretrain runs exist" to pick an SFT parent,
    or "which gen-sft runs exist" to find a card-generation model's latest fine-tune. Wraps
    registry.list_runs, which already supports both filters."""
    return {"runs": registry.list_runs(kind=kind, purpose=purpose)}


@app.get("/api/datapools")
def list_datapools():
    """Every training pool that currently has data available - the Data tab's Training Pools
    viewer uses this to populate its pool picker. A pool only appears once it actually has
    examples (e.g. a datagen/*.py script needs to have been run first for its pool to show up)."""
    return {"pools": datapools.list_pools()}


@app.get("/api/datapools/{pool_id}/sample")
def sample_datapool(pool_id: str, n: int = 20, seed: int | None = None):
    """A random subset of a pool's examples - the fast, default view. seed makes a given sample
    reproducible across reloads (e.g. for spot-checking the same handful of rows twice)."""
    try:
        pool = datapools.get_pool(pool_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"rows": pool.sample(n, seed)}


@app.get("/api/datapools/{pool_id}/page")
def page_datapool(pool_id: str, offset: int = 0, limit: int = 50):
    """One page of the complete set, in storage order, plus the total count so the frontend can
    render a pager - the "browse everything" counterpart to /sample's random subset."""
    try:
        pool = datapools.get_pool(pool_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"rows": pool.page(offset, limit), "total": pool.count(), "offset": offset, "limit": limit}


class SftStartRequest(BaseModel):
    parent_run_id: str  # a completed gen-pretrain run's id - see train_sft.run_sft's docstring
    sample_size: int | None = None
    batch_size: int
    val_split: float
    max_steps: int
    device: str = "auto"
    # Advanced, optional overrides for train_sft.py's SftTrainConfig defaults - omitting any of
    # them means the backend just uses its own default.
    lr: float | None = None
    warmup_steps: int | None = None
    grad_clip: float | None = None


class SftStartResponse(BaseModel):
    run_id: str


class SftStatusResponse(BaseModel):
    status: str
    points: list[dict]
    parent_run_id: str | None = None
    error: str | None = None


@app.post("/api/sft/start", response_model=SftStartResponse)
def start_sft(req: SftStartRequest):
    try:
        run_id = sft_service.start_run(
            parent_run_id=req.parent_run_id, sample_size=req.sample_size, batch_size=req.batch_size,
            val_split=req.val_split, max_steps=req.max_steps, device=req.device,
            lr=req.lr, warmup_steps=req.warmup_steps, grad_clip=req.grad_clip,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SftStartResponse(run_id=run_id)


@app.get("/api/sft/{run_id}", response_model=SftStatusResponse)
def sft_status(run_id: str):
    status = sft_service.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"no SFT run {run_id!r}")
    meta = status["meta"]
    return SftStatusResponse(
        status=meta.get("status", "unknown"), points=status["points"],
        parent_run_id=meta.get("parent_run_id"), error=meta.get("error"),
    )


@app.post("/api/sft/{run_id}/stop")
def stop_sft(run_id: str):
    return {"stopped": sft_service.stop_run(run_id)}


class CardGenRequest(BaseModel):
    run_id: str  # a completed gen-sft run's id
    mana_cost: str = ""
    type_line: str = ""
    colors: list[str] = []
    keywords: list[str] = []


@app.post("/api/generate/card")
def generate_card(req: CardGenRequest):
    """Generation from an already-small checkpoint is fast enough to answer synchronously
    (unlike training) - no background thread here, unlike /api/sft/start."""
    try:
        return train_sft.generate_card(
            req.run_id, mana_cost=req.mana_cost, type_line=req.type_line,
            colors=req.colors, keywords=req.keywords,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------- LoRA (game_state/deck_building on a public pretrained base) ----------
#
# See PLAN.md Phase 2.5 / CLAUDE.md for why these two purposes run a LoRA adapter on a frozen
# public base instead of a from-scratch model, and lora_train.py's module docstring for the
# training mechanics these endpoints launch in the background.


@app.get("/api/symbology")
def get_symbology():
    """The cached MTG symbol list new LoRA runs add as custom tokens (ingest_symbology.py) -
    the LoRA tab shows this read-only so a user can see what's actually being added before
    starting a run."""
    try:
        return {"symbols": ingest_symbology.symbol_strings()}
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load symbology ({exc.__class__.__name__}): {exc}. "
                   "Run `python -m mtg_rag symbology` once (needs network access to Scryfall).",
        ) from exc


@app.get("/api/lora/base-models")
def list_base_models():
    """BASE_MODEL_IDS as a plain list - the frontend's base-model picker reads this instead of
    hardcoding the id/license table twice (backend here, frontend types.ts)."""
    return {"base_models": [{"id": k, "hf_id": v} for k, v in BASE_MODEL_IDS.items()]}


class LoraStartRequest(BaseModel):
    purpose: str  # "game_state" | "deck_building"
    base_model_id: str
    mode: str = "pretrain"  # "pretrain" | "sft"
    source: str = "both"  # matches train.build_corpus(source=...) - "pretrain" mode only
    sample_size: int | None = None
    val_split: float = 0.1
    max_steps: int = 200
    device: str = "auto"
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    jsonl_path: str | None = None  # "sft" mode only - a datagen/*.py-produced dataset
    checkpoint_every: int | None = None
    keep_last_checkpoints: int | None = None
    # Advanced, optional overrides for lora_train.py's LoraTrainConfig defaults - omitting any
    # of them means the backend just uses its own default.
    lr: float | None = None
    warmup_steps: int | None = None
    grad_clip: float | None = None


class LoraStartResponse(BaseModel):
    run_id: str


class LoraStatusResponse(BaseModel):
    status: str
    points: list[dict]
    base_model_id: str | None = None
    mode: str | None = None
    error: str | None = None


@app.post("/api/lora/start", response_model=LoraStartResponse)
def start_lora(req: LoraStartRequest):
    try:
        run_id = lora_service.start_run(
            purpose=req.purpose, base_model_id=req.base_model_id, mode=req.mode, source=req.source,
            sample_size=req.sample_size, val_split=req.val_split, max_steps=req.max_steps, device=req.device,
            lr=req.lr, warmup_steps=req.warmup_steps, grad_clip=req.grad_clip,
            r=req.r, alpha=req.alpha, dropout=req.dropout, jsonl_path=req.jsonl_path,
            checkpoint_every=req.checkpoint_every, keep_last_checkpoints=req.keep_last_checkpoints,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return LoraStartResponse(run_id=run_id)


@app.get("/api/lora/{run_id}", response_model=LoraStatusResponse)
def lora_status(run_id: str):
    status = lora_service.get_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"no LoRA run {run_id!r}")
    meta = status["meta"]
    return LoraStatusResponse(
        status=meta.get("status", "unknown"), points=status["points"],
        base_model_id=meta.get("base_model_id"), mode=meta.get("mode"), error=meta.get("error"),
    )


@app.post("/api/lora/{run_id}/stop")
def stop_lora(run_id: str):
    return {"stopped": lora_service.stop_run(run_id)}


@app.post("/api/lora/{run_id}/pause")
def pause_lora(run_id: str):
    return {"paused": lora_service.pause_run(run_id)}


@app.post("/api/lora/{run_id}/resume")
def resume_lora(run_id: str):
    try:
        new_run_id = lora_service.resume_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"run_id": new_run_id}


class LoraGenerateRequest(BaseModel):
    run_id: str  # a completed gen-lora run's id
    prompt: str
    max_new_tokens: int = 200


@app.post("/api/lora/generate")
def generate_lora(req: LoraGenerateRequest):
    """Unlike /api/generate/card, this loads a multi-GB base model - slow on first call per
    base_model_id (cached afterward via lora_base._BASE_CACHE), so this can take noticeably
    longer than the from-scratch generator. No background thread regardless: a single
    generation call is still bounded (max_new_tokens), not an open-ended training loop."""
    import torch

    from .lora_base import load_base_with_adapters
    from .train import pick_device, pick_dtype

    run = registry.load_run(req.run_id)
    if run is None:
        raise HTTPException(status_code=400, detail=f"no run found: {req.run_id!r}")
    if run["meta"].get("status") != "completed" or run["meta"].get("kind") != "gen-lora":
        raise HTTPException(status_code=400, detail=f"run {req.run_id!r} is not a completed gen-lora run")
    if run["checkpoint_dir"] is None:
        raise HTTPException(status_code=400, detail=f"run {req.run_id!r} has no saved adapter")

    base_model_id = run["meta"]["base_model_id"]
    tokenizer, model = load_base_with_adapters(base_model_id, [(req.run_id, str(run["checkpoint_dir"]))])
    model.set_adapter(req.run_id)
    device = pick_device("auto")
    model.to(device)
    model.eval()

    idx = tokenizer(req.prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=pick_dtype(device)):
        out = model.generate(idx, max_new_tokens=req.max_new_tokens, temperature=0.8, top_k=20, do_sample=True)
    decoded = tokenizer.decode(out[0][idx.shape[1]:], skip_special_tokens=True)
    return {"text": decoded}


RULES_WEB_NODE_QUERY = "MATCH (n) WHERE n:Rule OR n:Glossary RETURN n"
RULES_WEB_EDGE_QUERY = "MATCH (a)-[e]->(b) WHERE (a:Rule OR a:Glossary) AND (b:Rule OR b:Glossary) RETURN e"
CARD_ATTRIBUTE_RELS = "HAS_SUPERTYPE|HAS_TYPE|HAS_SUBTYPE|HAS_COLOR|HAS_RARITY|IN_SET|HAS_KEYWORD|HAS_THEME"
CARDS_OVERVIEW_SAMPLE = 200
COMBINED_OVERVIEW_CARD_SAMPLE = 300


def _absorb(nodes: dict, edges: dict, rows):
    for row in rows:
        for cell in row:
            if isinstance(cell, Node):
                nodes[cell.id] = _serialize_node(cell)
            elif isinstance(cell, Edge):
                edges[cell.id] = _serialize_edge(cell)


@app.get("/api/graph/overview")
def graph_overview(graph: str):
    """Seed snapshot for a Graph tab's first paint - deliberately different per graph so the
    three tabs aren't visually indistinguishable at a glance:
    - rules: everything (~3,926 nodes - small enough to send whole).
    - cards: a deterministic sample of CARDS_OVERVIEW_SAMPLE cards (ordered by name) plus every
      attribute node/edge directly touching them, so the first paint actually shows cards fanning
      out to shared attributes - not the full ~35k cards, and not (the earlier mistake) an
      attribute-only cloud with zero edges. Format is excluded from CARD_ATTRIBUTE_RELS here only
      - every card is legal in ~15-20 formats, so including it would collapse the whole sample
      into one hairball around ~20 Format nodes - it's still fully queryable via the filter
      builder/console, just not in the default view.
    - combined: the same Rule/Glossary web as rules, plus a fringe of
      COMBINED_OVERVIEW_CARD_SAMPLE cards hanging off whichever glossary entries they share a
      keyword with - this graph's whole point is the rules<->cards bridge, so its first paint
      should show that bridge instead of looking identical to the rules tab."""
    g = _falkor_or_503(graph)
    nodes: dict = {}
    edges: dict = {}

    if graph == "rules":
        _absorb(nodes, edges, g.query(RULES_WEB_NODE_QUERY).result_set)
        _absorb(nodes, edges, g.query(RULES_WEB_EDGE_QUERY).result_set)
    elif graph == "cards":
        _absorb(nodes, edges, g.query(
            f"MATCH (c:Card) WITH c ORDER BY c.name LIMIT $limit "
            f"MATCH (c)-[e:{CARD_ATTRIBUTE_RELS}]->(n) RETURN c, e, n",
            {"limit": CARDS_OVERVIEW_SAMPLE},
        ).result_set)
    else:  # combined
        _absorb(nodes, edges, g.query(RULES_WEB_NODE_QUERY).result_set)
        _absorb(nodes, edges, g.query(RULES_WEB_EDGE_QUERY).result_set)
        _absorb(nodes, edges, g.query(
            "MATCH (gl:Glossary)<-[e:HAS_KEYWORD]-(c:Card) WITH gl, e, c LIMIT $limit RETURN c, e, gl",
            {"limit": COMBINED_OVERVIEW_CARD_SAMPLE},
        ).result_set)

    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


NEIGHBOR_LIMIT = 500


@app.get("/api/graph/neighbors")
def graph_neighbors(graph: str, node_id: int, label: str | None = None):
    """Click-to-expand: one node's immediate neighbors + the relationships connecting them.
    Always parameterized on the internal node id ($node_id below, never string-interpolated) -
    this is the only way the explorer's own clicks touch the graph; raw Cypher only ever runs
    through the console at /api/graph/cypher. `label` isn't needed for the match itself (ids are
    unique across the whole graph regardless of label) - accepted anyway since the frontend
    already knows it from the node it clicked, so round-tripping it back lets a future caller
    disambiguate/filter without an extra lookup.

    Capped at NEIGHBOR_LIMIT: the cards/combined graphs have much higher-degree hub nodes than
    rules ever did (e.g. a Format node like "legacy" touches nearly every card) - an unbounded
    click there would ship tens of thousands of nodes to the browser in one go."""
    g = _falkor_or_503(graph)
    res = g.query(
        "MATCH (n)-[e]-(m) WHERE id(n) = $node_id RETURN n, e, m LIMIT $limit",
        {"node_id": node_id, "limit": NEIGHBOR_LIMIT},
    )
    nodes, edges = {}, {}
    for n, e, m in res.result_set:
        nodes[n.id] = _serialize_node(n)
        nodes[m.id] = _serialize_node(m)
        edges[e.id] = _serialize_edge(e)
    return {
        "nodes": list(nodes.values()), "edges": list(edges.values()),
        "truncated": len(res.result_set) >= NEIGHBOR_LIMIT,
    }


GRAPH_CENTER_LIMIT = 500
GRAPH_CENTER_MAX_HOPS = 4


@app.get("/api/graph/center")
def graph_center(graph: str, node_id: int, hops: int = 1, label: str | None = None):
    """Double-click-to-recenter: node_id plus every node/edge within `hops` hops, in two
    queries instead of `hops` sequential /api/graph/neighbors round-trips. `hops` is
    interpolated directly into the Cypher pattern below rather than passed as a query parameter
    - FalkorDB (like Neo4j) requires a literal integer in a variable-length relationship pattern
    (`[*1..N]`), not a bound parameter. Safe here since hops is validated against a small
    int range first, same reasoning graph_overview's f-string-interpolated CARD_ATTRIBUTE_RELS
    already relies on - never raw user text.

    `label` isn't needed for the match itself (ids are unique across the whole graph) -
    round-tripped for the same reason /api/graph/neighbors accepts it."""
    if not (1 <= hops <= GRAPH_CENTER_MAX_HOPS):
        raise HTTPException(status_code=400, detail=f"hops must be between 1 and {GRAPH_CENTER_MAX_HOPS}, got {hops!r}")
    g = _falkor_or_503(graph)
    nodes, edges = {}, {}

    node_rows = g.query(
        f"MATCH (n) WHERE id(n) = $node_id "
        f"OPTIONAL MATCH (n)-[*1..{hops}]-(m) "
        f"RETURN DISTINCT n, m LIMIT $limit",
        {"node_id": node_id, "limit": GRAPH_CENTER_LIMIT},
    ).result_set
    _absorb(nodes, edges, node_rows)

    edge_rows = g.query(
        f"MATCH (n) WHERE id(n) = $node_id "
        f"MATCH p = (n)-[*1..{hops}]-(m) "
        f"UNWIND relationships(p) AS rel "
        f"RETURN DISTINCT rel LIMIT $limit",
        {"node_id": node_id, "limit": GRAPH_CENTER_LIMIT},
    ).result_set
    _absorb(nodes, edges, edge_rows)

    return {
        "nodes": list(nodes.values()), "edges": list(edges.values()),
        "truncated": len(node_rows) >= GRAPH_CENTER_LIMIT or len(edge_rows) >= GRAPH_CENTER_LIMIT,
    }


@app.get("/api/graph/degree")
def graph_degree(graph: str, node_id: int):
    """Two cheap counts for the node-details panel: distinct direct neighbors, and distinct
    nodes reachable within 2 hops (direct neighbors included in that second count - "how big
    does the neighborhood get at 2 hops," not "exactly 2 hops away"). Counts only, no node/edge
    payload - safe to call on every single click, unlike /api/graph/center."""
    g = _falkor_or_503(graph)
    direct = g.query(
        "MATCH (n) WHERE id(n) = $node_id MATCH (n)-[]-(m) RETURN count(DISTINCT m)",
        {"node_id": node_id},
    ).result_set[0][0]
    within_2_hops = g.query(
        "MATCH (n) WHERE id(n) = $node_id MATCH (n)-[*1..2]-(m) RETURN count(DISTINCT m)",
        {"node_id": node_id},
    ).result_set[0][0]
    return {"direct": direct, "within_2_hops": within_2_hops}


WRITE_KEYWORD_RE = re.compile(r"\b(CREATE|DELETE|SET|MERGE|REMOVE)\b", re.I)


class CypherRequest(BaseModel):
    graph: str
    query: str


@app.post("/api/graph/cypher")
def graph_cypher(req: CypherRequest):
    """The power-user console: runs a user-supplied Cypher string as-is against the selected
    graph (rules/cards/combined). The keyword check below is a basic guard against an accidental
    write from a text box in a browser tab, not a real multi-tenant security boundary - this is
    a local single-user app, so there's no sandboxing beyond "don't let a typo wipe the graph."
    Rows come back as plain JSON; any FalkorDB node/relationship found in a result row is
    serialized the same way the other two endpoints do, everything else (plain scalars from e.g.
    `RETURN count(r)`) passes through as-is."""
    if WRITE_KEYWORD_RE.search(req.query):
        raise HTTPException(status_code=400, detail="Write keywords (CREATE/DELETE/SET/MERGE/REMOVE) aren't allowed in the console.")
    g = _falkor_or_503(req.graph)
    try:
        res = g.query(req.query)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    columns = [h[1] for h in (res.header or [])]
    rows = [
        [_serialize_node(v) if isinstance(v, Node) else _serialize_edge(v) if isinstance(v, Edge) else v for v in row]
        for row in res.result_set
    ]
    return {"columns": columns, "rows": rows}
