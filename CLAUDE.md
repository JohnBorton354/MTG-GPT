# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

This is a **learning project first, portfolio piece second**. The explicit goals, in priority order:

1. Build real depth in **Elasticsearch / hybrid RAG** — BM25 + kNN, client-side RRF fusion, rerankers, server-side retrievers.
2. Build real depth in **PyTorch** — embedding models, fine-tuning, custom training loops — not just calling `sentence-transformers` as a black box.
3. Build real depth in **CUDA / GPU training mechanics** — batching, mixed precision, profiling, understanding where time and memory go on a training run.
4. Ship a genuinely useful, complete MTG rules + deck-building assistant along the way — not a toy.

Two hard scope rules that follow from goal 2 (and override anything that drifts from them):
- **No hosted LLM, anywhere, ever in the default or opt-in path.** Every answer is either
  deterministic retrieval (card info, rule lookup, card rulings — `route.NO_MODEL_ROUTES`) or a
  **self-trained** local model (game state Q&A, deck-building advice — `route.MODEL_ROUTES`),
  1M–50M parameters, trained from scratch on this project's own corpus. If a route has no trained
  model yet, say so plainly — never fall back to Anthropic/OpenAI/etc. to paper over that gap.
- **Commander/EDH is the only supported format for now**, explicitly temporary, to keep the
  deck-building model's training scope small (singleton, one banlist, one legality shape instead
  of many). `deck.py`'s `FORMAT_RULES` already supports others for when this gets extended later —
  don't rip that out, just don't build new format-specific training data/eval beyond Commander yet.

How this should shape work in this repo:
- When a task touches ES, PyTorch, or CUDA concepts, prefer explaining *why* an approach works over silently writing code that "just works." Surface tradeoffs (e.g. why RRF vs. a linear score combination, why a given batch size/precision choice, what `num_candidates` on a kNN query trades off).
- Don't reach for the highest-level abstraction just because it's fastest to ship. If a library call hides a concept the user is trying to learn, show the underlying mechanism at least once before using the convenience API.
- Keep learning-relevant pieces (query construction, fusion logic, training loop internals) visible and editable rather than buried behind helper functions.
- It's fine, and expected, to add things that exist mainly for learning value (a custom training script, a from-scratch reranker, a profiling pass) even when a pretrained/off-the-shelf component would be objectively simpler — call out that tradeoff explicitly when you do.
- Normal engineering judgment still applies to everything else (CLI parsing, file I/O, tests) — the "show your work" bar is for the three target skill areas above, not every line of code.

## Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d                       # Elasticsearch on :9200 (add --profile kibana for Kibana UI)
```

Ingest (build the two indices; must run before `use`/`ask`):
```bash
python -m mtg_rag.ingest_rules --file "data/MagicCompRules YYYYMMDD.txt" --recreate
python -m mtg_rag.ingest_cards --recreate                # embeds ~30k cards; slow on CPU
python -m mtg_rag.ingest_cards --recreate --no-vectors   # keyword-only, fast, no embedding model needed
```

Ask (no hosted LLM — retrieval always, plus a local model once one's trained for that purpose):
```bash
python -m mtg_rag use "question"                          # format defaults to commander
python -m mtg_rag use --deck examples/atraxa.txt "..."
python -m mtg_rag use                                     # interactive loop
python -m mtg_rag                                          # no args: numbered data/train/use menu
python -m mtg_rag.ask "question"                          # the standalone script still works too
```

Tests (fully offline — no Elasticsearch, no API key needed):
```bash
pytest -q
pytest tests/test_offline.py::test_name -q   # single test
```

Frontend + API (see PLAN.md for the model-builder/training/chat/compare architecture):
```bash
uvicorn mtg_rag.api:app --reload --port 8000     # needs ES up + ingested
cd frontend && npm run dev                       # http://localhost:5173
cd frontend && npx tsc -b --noEmit && npm run build   # typecheck / build
```

There is no lint/format config in the repo currently.

## Architecture

Question-answering pipeline (`ask.py` orchestrates):
```
prompt ──► hints.extract()  ── rule ids (702.19b), "rule 903", glossary/keyword terms
                               (deathtouch, first strike), [[Card Names]], format (EDH)
       ──► BM25 query  (multi_match + boosted exact terms from the hints)  ┐
       ──► kNN query   (bge-small embedding of the prompt)                 ┴► RRF fusion
       ──► + pinned rules you typed + rules the matched glossary entries cite
       ──► + exact card lookups, + format-filtered card search for deck questions
       ──► + deck legality check (optional)
       ──► route.classify() picks a purpose; the 3 "algorithm" purposes answer straight from
           retrieval, the 2 "model" purposes (game_state, deck_building) use a trained local
           run from the registry if one exists, else say so — never a hosted LLM
```

Module responsibilities:
- `config.py` — all tunables (ES URL, index names, embed model, RRF constant, runs dir) as env-overridable module constants. Read this first when anything needs tuning.
- `hints.py` — pure regex/string extraction of rule ids, section numbers, `[[card]]` tags, format aliases, and glossary-term matches from the raw prompt. No ES dependency, so it's the easiest module to unit test and to extend with new extraction logic.
- `cardnames.py` — card name variants (`name_variants`: full name, DFC front face, the pre-comma "called" name like *Narset, Enlightened Master* → "Narset") and `anonymize_self_references`, which masks a card's own name with `{self}` in text destined for *training* data (not the live ES index) so a contrastive embedding objective can't shortcut by literal string match.
- `route.py` — the single-source-of-truth router: `classify(query, hints) -> (purpose, scores)` over 5 purposes (`card_info`, `rules_lookup`, `card_rulings`, `game_state`, `deck_building`), a heuristic stub today (see PLAN.md for the trained-classifier upgrade). `NO_MODEL_ROUTES`/`MODEL_ROUTES` partition the 5 — only the latter two ever need a trained generator. Shared by `ask.py`/`cli.py` and `api.py` so there is exactly one routing implementation.
- `registry.py` — filesystem-based registry for trained model runs (`runs/<kind>-<timestamp>/`: `meta.json`, `arch.json`, `train.json`, `tokenizer.json`, `metrics.jsonl`, `checkpoint.pt`). No torch import — it only manages metadata/file layout; `train.py` decides what goes in `checkpoint.pt`.
- `train.py` — the real PyTorch pretraining loop (`train()`/`evaluate()`/`run_pretrain()`): next-token prediction over the ES corpus, with cooperative cancellation (`should_stop`), live sample generation (`generate_sample`) and per-layer activation snapshots (`capture_layer_stats`) logged into `registry.append_metric` at `eval_interval` cadence alongside val loss. `run_pretrain` takes an explicit architecture (`layers`/`n_embd`/`block_size`) rather than a tier-name lookup — every architecture the frontend's Build Model tab can construct trains through this one path, with no separate "preset" code path.
- `train_service.py` — background-thread orchestration so `api.py`'s `/api/train/start` can hand back a `run_id` immediately: `start_run`/`stop_run`/`get_status`, plus the readers (`_read_points`/`_read_samples`/`_read_layer_stats`) that reshape `train.py`'s sparse per-cadence JSONL records into the frontend's one-record-per-point shapes.
- `models/gpt.py` — a decoder-only transformer built from an arbitrary ordered list of heterogeneous layer specs (plain dicts, not a dataclass hierarchy — `registry.py` serializes `arch.json` via raw `json.dumps`), not a fixed repeated block. `GPT.__init__` dispatches each spec (`LAYER_BUILDERS`/`LAYER_VALIDATORS`, keyed by kind string) to a `PreNormResidual`-wrapped sublayer or a residual-free `StandaloneNorm`. Kinds: `attention`/`local_attention` (same class, optional `window_size` and grouped-query `n_kv_head`), `mlp`/`gated_mlp` (SwiGLU), `conv1d` (optionally depthwise), `norm` (LayerNorm or RMSNorm).
- `models/sizing.py` — `expand_uniform(n_layer, n_head)` expands the 4 named presets (nano/small/medium/large) into that same explicit layers shape; `estimate_params`/`describe` mirror `frontend/src/types.ts`'s `layerParamCount`/`estimateParamCount` per-kind formulas exactly, so the CLI's `--dry-run` and the frontend's live param counter always agree for any architecture.
- `retrieve.py` (`Retriever`) — the hybrid search core. Builds a glossary-term vocabulary from the rules index at construction time (`build_vocab`), then for rules and for cards independently: runs a BM25 `bool/should` query and a kNN query, fuses them client-side with reciprocal rank fusion (`rrf()`), and layers in pinned rule lookups + glossary `see_rules` expansion + exact/fuzzy/short-name card name lookup. RRF is deliberately done client-side (not via Elasticsearch's `rrf` retriever) so it works on any ES license/version — see the module docstring for how to move it server-side.
- `deck.py` — decklist text parsing (`parse_decklist`) and format legality checking (`check_deck`) against `FORMAT_RULES` (size, copy limits, color identity, sideboard). Takes a `lookup(name)` callback so it doesn't depend on `Retriever` directly — `check_deck` is called with `retriever.lookup_card`. Supports more than Commander already; the project is just not building new format-specific training/eval beyond Commander yet.
- `ask.py` — prompt/context assembly (`build_context`, `format_rule`, `format_card`) and `answer()`, which always prints the retrieval context plus the route decision; no hosted LLM call exists anywhere in this module.
- `cli.py` / `__main__.py` — `python -m mtg_rag` unified CLI (`data pull|view`, `train`, `use`), plus a no-subcommand numbered menu over the same functions the subparsers call. `train` pretrains a GPT on one of the 4 named presets (`--tier`, `--dry-run` for a param-count preview with no training, `--lr`/`--warmup-steps`/`--weight-decay`/`--grad-clip` overrides) — a full custom layer stack is a Build Model tab thing, not a CLI flag surface.
- `dataview.py` — the data-mode viewer/explainer: `--lookup` (which tier resolved a card name) and `--show-masking` (a card's oracle text before/after `cardnames.anonymize_self_references`).
- `embed.py` — thin wrapper around `sentence_transformers.SentenceTransformer`, lazily loaded and cached (`@lru_cache`). `embed_query` adds the bge-specific `QUERY_PREFIX` instruction that `embed_docs` does *not* use — asymmetric query/doc embedding is a bge v1.5 requirement, not a stylistic choice. This is a pretrained model used only for retrieval embeddings; it's not the "no hosted LLM" rule's concern since it runs fully locally — it's a planned future self-trained replacement (see PLAN.md), not a current violation.
- `parse_rules.py` — turns the raw Comprehensive Rules TXT into structured rule/glossary records. The parser logic to know about: the TOC repeats every heading, so the real body starts at the *second* occurrence of chapter "1."; subrules with no own title inherit the title of their parent top-level rule (`702.19b` → "Trample") via the short-untitled-text heuristic in `_parse_rules`; `embedding_text()` prepends section/title context so a lone subrule embeds meaningfully on its own.
- `ingest_rules.py` / `ingest_cards.py` — index builders, each split into `build_parser()`/`run(args)`/`main()` so `cli.py` can compose them. `ingest_cards.py` downloads Scryfall's `oracle_cards` and `rulings` bulk files as gzipped JSON-Lines (cached in `data/`, `--refresh` to re-download), flattens multi-face cards (split/transform/MDFC) via `_faces()`, populates the `short_name` field via `cardnames.name_variants`, and supports `--no-vectors` for a fast keyword-only index that needs no embedding model.
- `es.py` — the two index mappings (`RULES_MAPPING`, `CARDS_MAPPING`) and `create_index()`. Both indices carry a `dense_vector` field sized from `EMBED_DIMS`; changing `EMBED_MODEL` to a different dimensionality requires `--recreate`.
- `api.py` — FastAPI layer for `frontend/`. Thin wrapper, no new retrieval/training logic: `/api/cards/*` and `/api/rules/search` call `Retriever` directly; `/api/classify` wraps `route.classify` (not its own copy of the heuristic); `/api/train/start`/`/api/train/{run_id}`/`/api/train/{run_id}/stop` wrap `train_service.py`. ES connection failures surface as a 503 with a clear message rather than a 500.

`frontend/` (React + TypeScript + Vite) is the model workbench: Data/Build Model/Models/Training/Chat/Compare tabs — see PLAN.md for the full spec. "Build Model" designs a transformer architecture as an arbitrary ordered stack of heterogeneous layers (`types.ts`'s `ArchConfig`/`LayerBlock`, matching `models/gpt.py`'s `GPTConfig.layers` one-to-one, not a retrieval-pipeline graph) — only `game_state`/`deck_building` purposes get a trained model. Models, training runs, and chat history are client-side only (Zustand + localStorage); `registry.py` is the real backend store for completed/in-progress runs once a model is actually trained via the Training tab. `frontend/src/data/benchmarks.ts` and `sampleData.ts` are hand-checked seed data, not generated.

Data model: one Elasticsearch doc per rule/subrule and per glossary entry in `mtg-rules` (`kind: rule|glossary`), one doc per Oracle card (by `oracle_id`) in `mtg-cards`. Rule doc ids are `rule:<rule_id>`; glossary doc ids are `gloss:<slugified-title>` — both are relied on by `Retriever._get_rules`'s `mget` calls, so keep them stable.

Tests mock Elasticsearch entirely (`tests/test_retrieval_flow.py`'s `FakeES`) rather than hitting a real cluster, which is why the suite runs with no services up.
