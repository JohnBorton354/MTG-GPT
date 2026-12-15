"""Hybrid retrieval: keyword hints + BM25 + kNN, fused with reciprocal rank fusion.

RRF is done client-side so it works on any Elasticsearch license. If you're on a
license/version where the `rrf` retriever is available, you can move the fusion
server-side with a single `retriever: {rrf: {retrievers: [...]}}` request.
"""
from elasticsearch import helpers

from . import hints as H
from .config import CARDS_INDEX, RRF_K, RULES_INDEX
from .embed import embed_query
from .es import client

NO_VEC = ["vector"]


def rrf(*hit_lists, k=RRF_K):
    scores, docs = {}, {}
    for hits in hit_lists:
        for rank, h in enumerate(hits):
            scores[h["_id"]] = scores.get(h["_id"], 0.0) + 1.0 / (k + rank + 1)
            docs[h["_id"]] = h["_source"]
    order = sorted(scores, key=scores.get, reverse=True)
    return [{**docs[i], "_id": i, "_score": round(scores[i], 5)} for i in order]


class Retriever:
    def __init__(self, es=None):
        self.es = es or client()
        titles = [
            h["_source"]["title"]
            for h in helpers.scan(
                self.es, index=RULES_INDEX,
                query={"query": {"term": {"kind": "glossary"}}, "_source": ["title"]},
            )
        ]
        self.vocab = H.build_vocab(titles)

    # ---------- rules ----------
    def search_rules(self, query, hints, k=8, pool=50):
        should = [{"multi_match": {"query": query, "fields": ["title^3", "text", "examples^0.5", "section"]}}]
        for rid in hints.rule_ids:
            should += [
                {"term": {"rule_id": {"value": rid, "boost": 20}}},
                {"term": {"parent_id": {"value": rid, "boost": 8}}},
            ]
        for sec in hints.sections:
            should.append({"term": {"section_id": {"value": sec, "boost": 3}}})
        for t in hints.terms:
            should += [
                {"term": {"title.raw": {"value": t, "boost": 6}}},
                {"match_phrase": {"text": {"query": t, "boost": 2}}},
            ]
        bm25 = self.es.search(
            index=RULES_INDEX, size=pool, source_excludes=NO_VEC,
            query={"bool": {"should": should, "minimum_should_match": 1}},
        )["hits"]["hits"]
        knn = self.es.search(
            index=RULES_INDEX, size=pool, source_excludes=NO_VEC,
            knn={"field": "vector", "query_vector": embed_query(query), "k": pool, "num_candidates": 4 * pool},
        )["hits"]["hits"]
        fused = rrf(bm25, knn)[:k]

        # Rule numbers typed in the prompt are always included, ahead of everything else.
        pinned = self._get_rules(hints.rule_ids)
        # Glossary hits point at the rules that actually define the term; pull those in.
        refs = [r for d in fused if d.get("kind") == "glossary" for r in d.get("see_rules", [])]
        expanded = self._get_rules(refs[:4])
        return _dedupe(pinned + fused + expanded)

    def explain_rules(self, query, hints, k=10, pool=30):
        """Like search_rules, but returns the BM25-only and kNN-only hit lists too (normally
        computed and immediately discarded) alongside the RRF-fused result, each with real ES
        scores - for the Data tab's Query inspector, which exists to let you SEE whether the
        embedding model's kNN pass is actually surfacing the right rule, not just trust it.
        Deliberately skips search_rules's pinning/glossary-expansion/dedup steps - this is about
        showing raw retrieval mechanics, not assembling a final answer."""
        should = [{"multi_match": {"query": query, "fields": ["title^3", "text", "examples^0.5", "section"]}}]
        for rid in hints.rule_ids:
            should += [
                {"term": {"rule_id": {"value": rid, "boost": 20}}},
                {"term": {"parent_id": {"value": rid, "boost": 8}}},
            ]
        for sec in hints.sections:
            should.append({"term": {"section_id": {"value": sec, "boost": 3}}})
        for t in hints.terms:
            should += [
                {"term": {"title.raw": {"value": t, "boost": 6}}},
                {"match_phrase": {"text": {"query": t, "boost": 2}}},
            ]
        bm25 = self.es.search(
            index=RULES_INDEX, size=pool, source_excludes=NO_VEC,
            query={"bool": {"should": should, "minimum_should_match": 1}},
        )["hits"]["hits"]
        knn = self.es.search(
            index=RULES_INDEX, size=pool, source_excludes=NO_VEC,
            knn={"field": "vector", "query_vector": embed_query(query), "k": pool, "num_candidates": 4 * pool},
        )["hits"]["hits"]
        fused = rrf(bm25, knn)[:k]

        def pick(src):
            return {k2: src.get(k2) for k2 in ("rule_id", "title", "text", "kind")}

        return {
            "bm25": [{"id": h["_id"], "score": h["_score"], **pick(h["_source"])} for h in bm25[:k]],
            "knn": [{"id": h["_id"], "score": h["_score"], **pick(h["_source"])} for h in knn[:k]],
            "fused": [{"id": d["_id"], "score": d["_score"], **pick(d)} for d in fused],
        }

    def _get_rules(self, rule_ids):
        if not rule_ids:
            return []
        res = self.es.mget(index=RULES_INDEX, ids=[f"rule:{r}" for r in rule_ids], source_excludes=NO_VEC)
        return [{**d["_source"], "_id": d["_id"], "_score": None} for d in res["docs"] if d.get("found")]

    # ---------- cards ----------
    def lookup_card_candidates(self, name, limit=10):
        """Exact name -> front face of a DFC/split card -> short/'called' name -> fuzzy match.
        Returns every hit at whichever tier first produces any, instead of collapsing to one -
        so a genuinely ambiguous name (e.g. several different Narset planeswalkers all sharing
        that short_name) can be surfaced to the caller rather than silently guessing. An empty
        list means no tier matched anything."""
        n = name.strip().lower()
        for q in (
            {"term": {"name.raw": n}},
            {"term": {"front_name": n}},
            {"term": {"short_name": n}},
            {"match": {"name": {"query": name, "fuzziness": "AUTO", "operator": "and"}}},
        ):
            hits = self.es.search(index=CARDS_INDEX, size=limit, query=q, source_excludes=NO_VEC)["hits"]["hits"]
            if hits:
                exact = "match" not in q
                return [{**h["_source"], "_id": h["_id"], "_exact": exact} for h in hits]
        return []

    def lookup_card(self, name):
        """The single best-guess match (first candidate from lookup_card_candidates) - what
        every non-interactive caller (deck legality checks, the API, data-view) wants. Callers
        that can act on ambiguity themselves (e.g. the interactive chat flow in ask.py) should
        call lookup_card_candidates directly instead of guessing which one the user meant."""
        candidates = self.lookup_card_candidates(name, limit=1)
        return candidates[0] if candidates else None

    def search_cards(self, query, hints, k=8, pool=50):
        named = [c for c in (self.lookup_card(n) for n in hints.card_names) if c]
        if not hints.wants_cards or len(named) >= k:
            return named
        flt = [{"term": {"legal_formats": hints.format}}] if hints.format else []
        should = [{"multi_match": {"query": query, "fields": ["name^2", "type_line", "oracle_text", "rulings^0.3"]}}]
        should += [{"term": {"keywords": t}} for t in hints.terms]
        bm25 = self.es.search(
            index=CARDS_INDEX, size=pool, source_excludes=NO_VEC,
            query={"bool": {"should": should, "filter": flt, "minimum_should_match": 1}},
        )["hits"]["hits"]
        knn_spec = {"field": "vector", "query_vector": embed_query(query), "k": pool, "num_candidates": 4 * pool}
        if flt:
            knn_spec["filter"] = flt
        knn = self.es.search(index=CARDS_INDEX, size=pool, source_excludes=NO_VEC, knn=knn_spec)["hits"]["hits"]
        return _dedupe(named + rrf(bm25, knn))[: max(k, len(named))]

    def explain_cards(self, query, hints, k=10, pool=30):
        """Cards counterpart to explain_rules - see that method's docstring. Skips search_cards's
        exact-name-lookup short-circuit entirely (that path never touches BM25/kNN at all), since
        the point here is specifically the hybrid-search mechanics, not exact lookup."""
        flt = [{"term": {"legal_formats": hints.format}}] if hints.format else []
        should = [{"multi_match": {"query": query, "fields": ["name^2", "type_line", "oracle_text", "rulings^0.3"]}}]
        should += [{"term": {"keywords": t}} for t in hints.terms]
        bm25 = self.es.search(
            index=CARDS_INDEX, size=pool, source_excludes=NO_VEC,
            query={"bool": {"should": should, "filter": flt, "minimum_should_match": 1}},
        )["hits"]["hits"]
        knn_spec = {"field": "vector", "query_vector": embed_query(query), "k": pool, "num_candidates": 4 * pool}
        if flt:
            knn_spec["filter"] = flt
        knn = self.es.search(index=CARDS_INDEX, size=pool, source_excludes=NO_VEC, knn=knn_spec)["hits"]["hits"]
        fused = rrf(bm25, knn)[:k]

        def pick(src):
            return {k2: src.get(k2) for k2 in ("name", "type_line", "mana_cost", "oracle_text")}

        return {
            "bm25": [{"id": h["_id"], "score": h["_score"], **pick(h["_source"])} for h in bm25[:k]],
            "knn": [{"id": h["_id"], "score": h["_score"], **pick(h["_source"])} for h in knn[:k]],
            "fused": [{"id": d["_id"], "score": d["_score"], **pick(d)} for d in fused],
        }

    # ---------- both ----------
    def retrieve(self, query, k_rules=8, k_cards=6):
        hints = H.extract(query, self.vocab)
        return {
            "hints": hints,
            "rules": self.search_rules(query, hints, k=k_rules),
            "cards": self.search_cards(query, hints, k=k_cards),
        }


def _dedupe(docs):
    seen, out = set(), []
    for d in docs:
        if d["_id"] not in seen:
            seen.add(d["_id"])
            out.append(d)
    return out
