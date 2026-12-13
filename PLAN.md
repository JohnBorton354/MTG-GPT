# MTG-GPT Plan

## Vision

A Magic: The Gathering rules + deck-building assistant, **self-trained, no hosted LLM anywhere**
(see `CLAUDE.md`'s hard scope rules — this is a learning project for ES/RAG, PyTorch, and CUDA
training mechanics first). **Commander/EDH is the only supported format for now** — explicitly
temporary, chosen to keep the deck-building model's training scope small (singleton, one banlist,
one legality shape); `deck.py` already supports other formats for when this gets extended later.
A query first goes through a **router** that classifies which downstream component should handle
it, then that component answers.

## Model architecture

```
query ──► [Router / Classifier] ──┬─► Algorithm 1: Card info & legality lookup
                                   ├─► Algorithm 2: Official rule lookup
                                   ├─► Algorithm 3: Card rulings lookup
                                   ├─► Self-trained model 1: Game state / rules-interaction Q&A
                                   └─► Self-trained model 2: Deck-building advice & recommendations
```

| Component | Kind | Maps to existing code | Notes |
|---|---|---|---|
| Router / Classifier | small model | `route.py` | Classifies a query into one of the 5 routes below. Today: heuristic stub built on `hints.py`, shared by the CLI and `api.py`. Later: trained classifier (small transformer or linear head over embeddings). |
| 1. Card info & legality | algorithm (retrieval, no model) | `Retriever.lookup_card` + card doc's `legal_formats`/`banned_formats`/`restricted_formats` | Deterministic lookup, no generation needed. |
| 2. Official rule lookup | algorithm (retrieval, no model) | `Retriever.search_rules` (BM25 + kNN + RRF) | Returns cited rule text; no generation needed. |
| 3. Card rulings lookup | algorithm (retrieval, no model) | `Retriever.lookup_card` → `rulings` field | Deterministic lookup, no generation needed. |
| Self-trained model 1: Game state / ruling Q&A | self-trained generator, 1M-50M params | `retriever.retrieve` + `build_context` (`ask.py`), generation not yet built | Multi-rule, multi-card reasoning (e.g. combat tricks, triggered-ability ordering) that a single lookup can't answer. No hosted LLM, ever — until a run exists in `registry.py`, this purpose just reports "no trained model yet." |
| Self-trained model 2: Deck-building advice | self-trained generator, 1M-50M params | `deck.check_deck` + `retriever`, Commander-only for now | Legality is hard-checked first (deterministic); only strategic suggestions ("what to cut/add") go through the trained model, scoped to the commander's color identity. |

The 3 algorithms are intentionally not model calls at all — they're the fast, deterministic path.
Routing to an algorithm when one suffices keeps the system cheap and precise; the 2 self-trained
models are reserved for questions that genuinely require reasoning over multiple retrieved facts,
and neither one is a hosted API call at any point, including as a fallback.

## Phases

1. **Phase 0 (done):** CLI + hybrid ES retrieval + deck legality (`mtg_rag/*`), plus the
   card-name/registry/routing/CLI work from the project's own implementation plan
   (`cardnames.py`, `route.py`, `registry.py`, `cli.py` — see that plan's Phases 1-2).
2. **Phase 1 (this effort):** Frontend application — see below. FastAPI backend is stood up
   only as far as the frontend's Data tab needs (card/rule search wrapping `retrieve.py`) plus
   `/api/classify` (wraps `route.py`); the 2 self-trained models are stubbed/simulated in the UI,
   since no trained model exists yet. The "Build Model" tab designs a transformer architecture
   (layers/heads/embedding dim), not a retrieval-pipeline graph.
3. **Phase 2:** Tokenizer + model architectures + a real causal-LM pretraining loop (PyTorch,
   the project's #2 learning goal) are built (`mtg_rag/train.py`, `models/gpt.py`,
   `tokenizer.py`) and wired end to end: `python -m mtg_rag train` and the frontend's Training
   tab (via `/api/train`, `mtg_rag/train_service.py`) both launch real runs. `models/gpt.py` was
   generalized to build *any* ordered layer stack the Build Model tab can construct (not just the
   4 uniform nano/small/medium/large presets) - every architecture, including custom/hybrid
   stacks, trains for real now; `training/simulate.ts`'s curve is only a fallback for a
   genuinely unreachable backend. The layer-kind palette grew beyond attention/mlp/conv1d/norm to
   include gated MLP (SwiGLU), local/windowed attention, grouped-query attention (`n_kv_head`),
   RMSNorm, and depthwise conv1d - each a real, documented param/capability tradeoff, not just a
   cosmetic option (see `LAYER_KINDS` in `types.ts` and the Build Model tab's Layer guide card).
   Training hyperparameters (learning rate, warmup steps, weight decay, grad clip) are exposed
   as an Advanced section in the Training tab. Training is no longer just a loss curve: a Live
   sample generation card shows raw `model.generate()` output at each eval checkpoint, LR/grad-norm
   mini-charts and a tokens/sec readout sit alongside the loss chart, and a Live activation
   diagram reuses the Build Model tab's architecture diagram, tinting each layer by its measured
   mean |activation| at the most recent checkpoint. Still pending: purpose-specific fine-tuning
   (SFT) for `game_state`/`deck_building`, which needs a labeled dataset that doesn't exist yet,
   and the real router/classifier (trained on logged query→route pairs), a stretch goal of this
   phase rather than a prerequisite for it.
4. **Phase 3:** Eval set + recall@k measurement (per README "Next steps"), reranker, MTR index.

## Frontend application

Stack: **React + TypeScript (Vite)**, **FastAPI** backend, **Node** tooling. Single-page app,
tab-based navigation. No server-side model persistence yet — models/training/chat state lives
in the browser (Zustand + localStorage) until Phase 2 needs a real backend store.

### Tabs

1. **Data** — browse/search the underlying data: cards (name, oracle text, legality, rulings)
   and rules (by id or full-text). Calls the FastAPI data endpoints, which wrap
   `Retriever.lookup_card` / `search_rules`. Falls back to a small bundled sample dataset when
   Elasticsearch isn't reachable, so the UI is always demoable.
2. **Build Model** — a drag-and-drop canvas (node-graph editor) for assembling a model out of
   data-input/processing blocks (e.g. Cards Index, Rules Index, Decklist Input, Hints Extractor,
   BM25 Search, kNN Search, RRF Fusion, LLM Call, Classifier Head, Output). The user names the
   model, assigns it a **purpose** (one of the 5 routes above), wires blocks together, and saves
   it. A saved model is pushed to the Models tab marked **untrained**.
3. **Models** — list of all created models, grouped/sorted by status (untrained / training /
   trained) and purpose. Click through to view a model's block diagram, delete it, or send it to
   the Training tab.
4. **Training** — pick an untrained model, choose how its data is pulled in (source index,
   sample size, batch size, train/val split, plus an Advanced section for lr/warmup/weight
   decay/grad clip), and start a real PyTorch pretraining run for any architecture (falls back
   to a simulated curve only if the backend is unreachable). Live-visualizes loss/val-loss, a
   learning-rate and gradient-norm chart, a tokens/sec readout, a live sample-generation card
   (raw `model.generate()` output at each eval checkpoint), and a live per-layer activation
   diagram (the Build Model tab's architecture diagram, tinted by measured activation). The
   live-visualization toggle only affects the simulated fallback's rendering cadence, not real
   runs, which always poll the backend at a fixed interval regardless.
5. **Chat** — pick a topic (or "All") and a trained model, then prompt it. Routes through the
   model's assigned purpose; responses are stubbed until Phase 2/3 wire real inference.
6. **Compare** — pick a purpose (one of the 5 routes) and see that purpose's benchmark suite:
   a fixed set of prompts with known/expected answers (expected rule id for rules lookup,
   expected ruling/card for card rulings and card info, expected legal/illegal + citation for
   game state and deck building). Run every model the user has created for that purpose against
   it and compare scores (accuracy / recall@k) side by side. Target size per purpose is
   100–200 labeled prompts (mirrors the README's "eval set" next step); this phase ships a
   smaller hand-authored seed set (~15–20 per purpose) with the same shape so swapping in the
   full set later is a data drop, not a UI change. Authoring the full 500–1000-prompt benchmark
   corpus is tracked separately as a content task, not a frontend task.

### Backend (minimal, this phase)

`mtg_rag/api.py` — FastAPI app, CORS-enabled for the Vite dev server:
- `GET /api/cards/search?q=` — wraps `Retriever.search_cards` / `lookup_card`.
- `GET /api/rules/search?q=` — wraps `Retriever.search_rules`.
- `POST /api/classify` — heuristic stub (reuses `hints.extract`) returning a route + per-class
  confidence, so the frontend has something real-ish to visualize before a trained classifier exists.
- `POST /api/train/start`, `GET /api/train/{run_id}`, `POST /api/train/{run_id}/stop` — real
  pretraining runs (`mtg_rag/train_service.py` launches `train.run_pretrain` on a background
  thread; the frontend polls status rather than anything push-based).

Elasticsearch connection failures are caught and surfaced as a clear JSON error rather than a
500 crash, since standing up ES + ingesting data is out of scope for this frontend-focused phase.
