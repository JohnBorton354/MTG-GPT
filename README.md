# MTG Rules & Deck-Building RAG

Answers Magic: The Gathering rules and deck-building questions using **Elasticsearch
hybrid search** (BM25 keywords + dense vectors) over the official Comprehensive Rules,
the glossary, and Scryfall card Oracle text and rulings. Answers cite rule numbers.

## How a question flows

```
prompt ──► hints.extract()  ── rule ids (702.19b), "rule 903", glossary/keyword terms
                               (deathtouch, first strike), [[Card Names]], format (EDH)
       ──► BM25 query  (multi_match + boosted exact terms from the hints)  ┐
       ──► kNN query   (bge-small embedding of the prompt)                 ┴► RRF fusion
       ──► + pinned rules you typed + rules the matched glossary entries cite
       ──► + exact card lookups, + format-filtered card search for deck questions
       ──► + deck legality check (optional)
       ──► retrieved context is the answer; a self-trained local model (once trained, see
           PLAN.md) generates for game_state/deck_building, citing [rule] and [[card]]
```

No hosted LLM: every answer is either pure retrieval (card info, rule lookup, card rulings) or,
once one is trained, a small self-trained model running locally for the two purposes that need
generation (game state Q&A, deck-building advice).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d                       # Elasticsearch on :9200  (add --profile kibana for Kibana)
```

1. **Rules:** download the **TXT** Comprehensive Rules from https://magic.wizards.com/en/rules
   into `data/`, then:
   ```bash
   python -m mtg_rag.ingest_rules --file "data/MagicCompRules 20260619.txt" --recreate
   ```
2. **Cards + rulings** (downloads Scryfall bulk data automatically):
   ```bash
   python -m mtg_rag.ingest_cards --recreate                # embeds ~30k cards; slow on CPU
   python -m mtg_rag.ingest_cards --recreate --no-vectors   # keyword-only, fast
   ```

## Use

```bash
python -m mtg_rag use "Does [[Questing Beast]] deathtouch + trample let me assign 1 damage per blocker?"
python -m mtg_rag use "what does 702.19c say about planeswalkers"
python -m mtg_rag use --deck examples/atraxa.txt "Is this legal? What should I cut?"
python -m mtg_rag use                                       # interactive
python -m mtg_rag                                            # no args: numbered menu over data/train/use
```

`python -m mtg_rag.ask` still works standalone (same `answer()` under the hood).

Prompt conventions that sharpen retrieval:
- `[[Card Name]]` for cards (same as the Scryfall chat bots)
- Rule numbers like `702.19b`, or `rule 903` for a whole section
- Commander/EDH is the only supported format for now (temporary, to keep the deck-building
  model's training scope small — see PLAN.md); `--format` defaults to it.

Decklists accept plain `4 Card Name`, `1x Card`, Arena/Moxfield exports with
`(SET) 123`, `Commander` / `Deck` / `Sideboard` headers, and `SB:` lines.

## Frontend / model workbench

A React + TypeScript app (model builder, training viz, chat, benchmark comparison — see
`PLAN.md`) backed by a thin FastAPI layer over `retrieve.py`. The Build Model tab's architecture
designer and the Training tab's PyTorch pretraining are both real: any layer stack it can
construct (attention/local-attention/mlp/gated-mlp/conv1d/norm, including grouped-query
attention and RMSNorm) trains for real via `/api/train`, with live loss/LR/grad-norm charts, a
live sample-generation feed, and a live per-layer activation diagram alongside it.

```bash
uvicorn mtg_rag.api:app --reload --port 8000     # backend, needs ES up + ingested (see above)
cd frontend && npm install && npm run dev        # frontend, http://localhost:5173
```

Or, once `frontend/` dependencies are installed, use the start/stop scripts (Elasticsearch +
backend + frontend, opens your browser automatically; safe to re-run). Use `pwsh`, not legacy
Windows `powershell` — the latter silently fails to launch the background processes when
invoked with `-File` (see the `.NOTES` in `scripts/start.ps1`):
```powershell
pwsh -ExecutionPolicy Bypass -File scripts/start.ps1
pwsh -ExecutionPolicy Bypass -File scripts/stop.ps1          # leaves Elasticsearch running
pwsh -ExecutionPolicy Bypass -File scripts/stop.ps1 -Docker  # also stops Elasticsearch
```

## Tests

```bash
pytest -q     # offline: parser, keyword extraction, deck checks, retrieval flow with a fake ES
```

## Files

| File | Role |
|---|---|
| `mtg_rag/parse_rules.py` | Splits the CR text into rule/subrule/glossary records; subrules inherit titles (702.19b → Trample) |
| `mtg_rag/hints.py` | Keyword extraction from the prompt |
| `mtg_rag/retrieve.py` | Hybrid BM25 + kNN retrieval with client-side RRF, pinning and glossary expansion |
| `mtg_rag/deck.py` | Decklist parsing and legality (size, copies, bans, color identity) |
| `mtg_rag/cardnames.py` | Card name variants (short/"called" names) + self-reference masking for training text |
| `mtg_rag/route.py` | Query → purpose routing heuristic (shared by the CLI and `api.py`) |
| `mtg_rag/registry.py` | Filesystem-based registry for trained model runs (`runs/<kind>-<timestamp>/`) |
| `mtg_rag/ask.py` | Prompt/context assembly + `answer()`; no hosted LLM |
| `mtg_rag/cli.py` | `python -m mtg_rag` — unified data/train/use CLI |
| `mtg_rag/ingest_*.py` | Index builders |
| `mtg_rag/models/gpt.py` | Decoder-only transformer built from an arbitrary heterogeneous layer stack (attention/local-attention/mlp/gated-mlp/conv1d/norm) |
| `mtg_rag/models/sizing.py` | Param-count estimation mirroring the frontend's formulas; expands the 4 named presets into an explicit layer list |
| `mtg_rag/train.py` | Real PyTorch pretraining loop: AdamW + warmup/cosine LR, live sample generation, per-layer activation snapshots |
| `mtg_rag/train_service.py` | Background-thread training orchestration backing `/api/train/*` |
| `mtg_rag/api.py` | FastAPI layer for the frontend (thin wrapper over `retrieve.py` + `train_service.py`) |

## Next steps worth doing

- **Eval set:** 50–100 rules questions with known answer rules; measure recall@k for
  BM25 alone, kNN alone, and hybrid. This is what makes it a portfolio piece.
- Server-side fusion with Elasticsearch's `rrf` retriever, and a reranker
  (`text_similarity_reranker` or a local cross-encoder) on the top 30.
- Index the Magic Tournament Rules (MTR) as a third source for tournament/REL questions.
- Wrap `ask.answer` in FastAPI and point a chat UI or a custom GPT's Actions at it.
