"""Export the Elasticsearch corpus into FalkorDB as three separate graphs, for the frontend's
Graph tabs (visual explorer + Cypher console, one tab per graph) and for exploring directly via
FalkorDB's own bundled browser UI ("FalkorDB Lite", see docker-compose.yml).

Not live-synced with ingest_rules.py/ingest_cards.py on purpose - this is a separate, on-demand
export you rerun after re-ingesting, same relationship ingest_cards.py's own bulk-data caching
already has to "rerun manually after set releases."

Three graphs instead of one (see mtg_rag/graph.py for the client, mtg_rag/config.py's
GRAPH_NAMES for the names):

  "rules" - the Comprehensive Rules + glossary, structurally:
    (:Rule {rule_id, title, section, chapter, text})
    (:Glossary {title})
    (:Rule)-[:SUBRULE_OF]->(:Rule)        - from the existing parent_id field
    (:Rule)-[:REFERENCES]->(:Rule)        - rule ids cited INSIDE another rule's own text
    (:Glossary)-[:DEFINED_BY]->(:Rule)    - from the existing see_rules field

  "cards" - card attributes with zero rules content, one node type per facet already faceted in
  the Card Browser (api.py's CARD_FACET_FIELDS):
    (:Card {oracle_id, name, mana_cost, type_line, keywords})
    (:Supertype|Type|Subtype|Color|Rarity|Format|Keyword {name})
    (:Set {code, name})
    (:Card)-[:HAS_SUPERTYPE|HAS_TYPE|HAS_SUBTYPE|HAS_COLOR|HAS_RARITY|LEGAL_IN|HAS_KEYWORD]->(...)
    (:Card)-[:IN_SET]->(:Set)
  This graph's Keyword nodes are deliberately separate from "rules"' Glossary nodes - this graph
  has no rules content at all, by design (that bridge is what "combined" is for).

  "combined" - the rules<->cards bridge: same Rule/Glossary shape as "rules", plus
    (:Card {oracle_id, name, mana_cost, type_line, keywords})
    (:Card)-[:HAS_KEYWORD]->(:Glossary)   - a card's keywords matched against glossary titles
  This is intentionally narrower than "cards" - its only job is showing a keyword's defining
  rule *and* the cards that have it in one subgraph, not full card-attribute exploration.

Card-to-card edges are out of scope in all three: deriving them well (explicit name-mentions in
oracle text, or shared color identity) is its own non-trivial scan with a real risk of either a
near-empty or a near-complete (unhelpful) graph depending on the heuristic chosen - a natural v2
once these graphs are proven useful, not an oversight here.

    python -m mtg_rag export-graph --recreate                 # rebuilds all three
    python -m mtg_rag export-graph --recreate --graph cards    # just one
"""
import argparse
import re

from elasticsearch import helpers

from .config import CARDS_INDEX, GRAPH_NAMES, RULES_INDEX
from .es import client as es_client
from .graph import get_graph

BATCH_SIZE = 1000
RULE_REF_RE = re.compile(r"\b(\d{3}\.\d+[a-z]?)\b")

CARD_FIELDS = [
    "oracle_id", "name", "mana_cost", "type_line", "oracle_text",
    "card_supertypes", "card_types", "card_subtypes",
    "colors", "keywords", "rarity", "set", "set_name", "legal_formats",
]

# Commander-deckbuilding archetypes a card can thematically belong to - unlike every other
# attribute category above, there's no ES field for this; it's heuristically derived from
# oracle_text via these regexes (case-insensitive). Inherently fuzzy/approximate (a card can
# easily be a strong thematic fit without using any of these exact phrasings) - a starting set
# worth refining later, not a precise classifier.
THEME_PATTERNS: dict[str, list[str]] = {
    "Spellslinger": [r"instant or sorcery spell", r"whenever you cast an instant", r"whenever you cast a sorcery", r"magecraft"],
    "Lifegain": [r"you gain life", r"gains? \S+ life", r"lifelink"],
    "Aristocrats": [r"whenever .+ dies", r"sacrifice a creature", r"sacrifice another creature"],
    "Tokens": [r"create[s]? (a|one|two|three|x) .*token"],
    "Graveyard": [r"from (a|your) graveyard", r"\bmill(s|ed)?\b"],
    "+1/+1 Counters": [r"\+1/\+1 counter"],
    "Artifacts": [r"artifact you control", r"whenever (an|another) artifact"],
    "Tribal": [r"choose a creature type", r"creatures? of the chosen type", r"other creatures you control of"],
    "Ramp": [r"search your library for a .*land", r"additional lands?"],
    "Reanimator": [r"from a graveyard to the battlefield", r"return .*creature card.*from your graveyard to the battlefield"],
}
_COMPILED_THEME_PATTERNS = {
    theme: [re.compile(p, re.I) for p in patterns] for theme, patterns in THEME_PATTERNS.items()
}


def _detect_themes(oracle_text):
    """Pure function (no ES/FalkorDB) - see THEME_PATTERNS for the heuristic and its caveats."""
    text = oracle_text or ""
    return sorted(theme for theme, patterns in _COMPILED_THEME_PATTERNS.items() if any(p.search(text) for p in patterns))
# (node label, card field, relationship type) for every single-valued-*list* card attribute -
# the one place "a card's N-th attribute becomes an attribute node + edge" is defined, reused by
# export_card_attributes for every category it writes. Rarity is NOT here: unlike every field
# below, it's a single string on the card doc (e.g. "common"), not a list - looping `for value in
# c.get(field)` over a bare string iterates its *characters*, which is exactly the bug this
# split-out fixed (see _rarity_bucket/the dedicated Rarity block in export_card_attributes).
ATTRIBUTE_EDGES = [
    ("Supertype", "card_supertypes", "HAS_SUPERTYPE"),
    ("Type", "card_types", "HAS_TYPE"),
    ("Subtype", "card_subtypes", "HAS_SUBTYPE"),
    ("Color", "colors", "HAS_COLOR"),
    ("Format", "legal_formats", "LEGAL_IN"),
    ("Keyword", "keywords", "HAS_KEYWORD"),
]

# Scryfall's raw rarity values ("common"/"uncommon"/"rare"/"mythic"/"special"/"bonus"/...)
# collapse to exactly 5 graph categories - abbreviated (matching how Color nodes already use
# bare "W"/"U"/"B"/"R"/"G" codes as their `name`) so the graph's legend/filter dropdown stays
# compact. Anything outside the 4 named rarities (promo-only "special"/"bonus" rarities, or a
# missing value) buckets into "Other"/"X".
RARITY_BUCKETS = {
    "common": ("Common", "C"),
    "uncommon": ("Uncommon", "U"),
    "rare": ("Rare", "R"),
    "mythic": ("Mythic Rare", "M"),
}
OTHER_RARITY = ("Other", "X")


def _rarity_bucket(raw):
    """Pure function (no ES/FalkorDB) - returns (full_name, abbr) for a card's raw rarity
    string. See RARITY_BUCKETS for the 5-category scheme."""
    return RARITY_BUCKETS.get((raw or "").lower(), OTHER_RARITY)


def _extract_rule_refs(text, own_id):
    """Rule ids cited inside `text`, excluding a self-reference to own_id. Pure function (no
    ES/FalkorDB), the one piece of this module worth unit-testing directly - same reasoning
    every other pure extraction helper in this codebase (cardnames.anonymize_self_references,
    train_embed.py's _card_pair) gets its own test while the ES-scanning code around it doesn't."""
    return sorted({m for m in RULE_REF_RE.findall(text or "") if m != own_id})


# Every (label, property) pair this module ever looks a node up by in a MATCH/MERGE clause.
# Without an index, each of those lookups falls back to a full label scan - fine at the rules
# graph's scale (~4k nodes), but catastrophic at the cards graph's: 35k Card nodes x up to ~20
# edges each turns "find the one Card with this oracle_id" into a 35k-comparison scan repeated
# per edge, per batch row. Confirmed directly: before these indices existed, writing just the
# LEGAL_IN edges turned a job that should take minutes into one still running after hours.
INDEXED_PROPERTIES = [
    ("Rule", "rule_id"), ("Glossary", "title"), ("Card", "oracle_id"), ("Set", "code"),
    *[(label, "name") for label, _field, _rel in ATTRIBUTE_EDGES],
    ("Theme", "name"), ("Rarity", "name"),
]


def _ensure_indices(graph):
    """Idempotent - CREATE INDEX errors if the index already exists, caught and ignored, the
    same "best-effort, already-there is fine" spirit _maybe_recreate uses for graph.delete()."""
    for label, prop in INDEXED_PROPERTIES:
        try:
            graph.query(f"CREATE INDEX FOR (n:{label}) ON (n.{prop})")
        except Exception:
            pass


def _batched(rows, size=BATCH_SIZE):
    rows = list(rows)
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _write(graph, cypher, rows, label):
    rows = list(rows)
    for batch in _batched(rows):
        graph.query(cypher, {"rows": batch})
    print(f"  {label}: {len(rows)}")


def _card_rows(es):
    """One ES scan of mtg-cards, shared by export_card_attributes and export_combined so
    "what fields a Card node carries" (in particular, keywords - see its own property, not just
    an edge) is defined in exactly one place."""
    rows = []
    query = {"query": {"match_all": {}}}
    for hit in helpers.scan(es, index=CARDS_INDEX, query=query, source=CARD_FIELDS):
        rows.append(hit["_source"])
    return rows


def export_rules_graph(graph, es):
    """Rule/Glossary nodes, SUBRULE_OF, REFERENCES, DEFINED_BY edges."""
    _ensure_indices(graph)
    rule_rows, subrule_rows, ref_rows = [], [], []
    glossary_rows, defined_by_rows = [], []

    query = {"query": {"match_all": {}}}
    fields = ["kind", "rule_id", "parent_id", "section", "chapter", "title", "text", "see_rules"]
    for hit in helpers.scan(es, index=RULES_INDEX, query=query, source=fields):
        src = hit["_source"]
        if src.get("kind") == "rule":
            rule_rows.append({
                "rule_id": src["rule_id"], "title": src.get("title") or "",
                "section": src.get("section") or "", "chapter": src.get("chapter") or "",
                "text": src.get("text") or "",
            })
            if src.get("parent_id"):
                subrule_rows.append({"child": src["rule_id"], "parent": src["parent_id"]})
            for ref in _extract_rule_refs(src.get("text"), src["rule_id"]):
                ref_rows.append({"from": src["rule_id"], "to": ref})
        else:  # glossary
            title = src.get("title") or ""
            glossary_rows.append({"title": title, "text": src.get("text") or ""})
            for rule_id in src.get("see_rules") or []:
                defined_by_rows.append({"title": title, "rule_id": rule_id})

    _write(graph, "UNWIND $rows AS row MERGE (r:Rule {rule_id: row.rule_id}) "
                  "SET r.title = row.title, r.section = row.section, r.chapter = row.chapter, r.text = row.text",
           rule_rows, "Rule nodes")
    _write(graph, "UNWIND $rows AS row MERGE (g:Glossary {title: row.title}) SET g.text = row.text",
           glossary_rows, "Glossary nodes")
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (child:Rule {rule_id: row.child}), (parent:Rule {rule_id: row.parent}) "
                  "MERGE (child)-[:SUBRULE_OF]->(parent)",
           subrule_rows, "SUBRULE_OF edges")
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (a:Rule {rule_id: row.from}), (b:Rule {rule_id: row.to}) "
                  "MERGE (a)-[:REFERENCES]->(b)",
           [r for r in ref_rows if r["to"] in {rr["rule_id"] for rr in rule_rows}], "REFERENCES edges")
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (g:Glossary {title: row.title}), (r:Rule {rule_id: row.rule_id}) "
                  "MERGE (g)-[:DEFINED_BY]->(r)",
           [d for d in defined_by_rows if d["rule_id"] in {rr["rule_id"] for rr in rule_rows}], "DEFINED_BY edges")


def _write_card_nodes(graph, card_rows):
    rows = [{
        "oracle_id": c["oracle_id"], "name": c.get("name") or "",
        "mana_cost": c.get("mana_cost") or "", "type_line": c.get("type_line") or "",
        "keywords": c.get("keywords") or [],
    } for c in card_rows]
    _write(graph, "UNWIND $rows AS row MERGE (c:Card {oracle_id: row.oracle_id}) "
                  "SET c.name = row.name, c.mana_cost = row.mana_cost, "
                  "c.type_line = row.type_line, c.keywords = row.keywords",
           rows, "Card nodes")


def export_card_attributes(graph, card_rows):
    """Card nodes plus one attribute-node-type + edge per facet category (see ATTRIBUTE_EDGES),
    a derived Theme category (see THEME_PATTERNS), and Set nodes (handled separately below since
    a Set carries both a code and a full name, unlike every other attribute which is just a bare
    name)."""
    _ensure_indices(graph)
    _write_card_nodes(graph, card_rows)

    for c in card_rows:
        c["_themes"] = _detect_themes(c.get("oracle_text"))

    for node_label, field, rel_type in [*ATTRIBUTE_EDGES, ("Theme", "_themes", "HAS_THEME")]:
        node_rows, edge_rows = [], []
        for c in card_rows:
            for value in c.get(field) or []:
                node_rows.append({"name": value})
                edge_rows.append({"oracle_id": c["oracle_id"], "value": value})
        _write(graph, f"UNWIND $rows AS row MERGE (n:{node_label} {{name: row.name}})",
               node_rows, f"{node_label} nodes")
        _write(graph, f"UNWIND $rows AS row "
                      f"MATCH (c:Card {{oracle_id: row.oracle_id}}), (n:{node_label} {{name: row.value}}) "
                      f"MERGE (c)-[:{rel_type}]->(n)",
               edge_rows, f"{rel_type} edges")

    # Rarity: a scalar field bucketed to exactly 5 categories (see RARITY_BUCKETS), handled
    # separately from the generic loop above rather than forced into its list-of-values shape.
    rarity_node_rows, rarity_edge_rows = [], []
    for c in card_rows:
        full, abbr = _rarity_bucket(c.get("rarity"))
        rarity_node_rows.append({"name": abbr, "full": full})
        rarity_edge_rows.append({"oracle_id": c["oracle_id"], "value": abbr})
    _write(graph, "UNWIND $rows AS row MERGE (n:Rarity {name: row.name}) SET n.full = row.full",
           rarity_node_rows, "Rarity nodes")
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (c:Card {oracle_id: row.oracle_id}), (n:Rarity {name: row.value}) "
                  "MERGE (c)-[:HAS_RARITY]->(n)",
           rarity_edge_rows, "HAS_RARITY edges")

    set_rows, set_edge_rows = [], []
    for c in card_rows:
        code = c.get("set")
        if not code:
            continue
        set_rows.append({"code": code, "name": c.get("set_name") or code})
        set_edge_rows.append({"oracle_id": c["oracle_id"], "code": code})
    _write(graph, "UNWIND $rows AS row MERGE (s:Set {code: row.code}) SET s.name = row.name",
           set_rows, "Set nodes")
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (c:Card {oracle_id: row.oracle_id}), (s:Set {code: row.code}) "
                  "MERGE (c)-[:IN_SET]->(s)",
           set_edge_rows, "IN_SET edges")


def export_combined(graph, es, card_rows):
    """Rules/glossary (same shape as "rules") plus Card nodes and HAS_KEYWORD edges straight to
    Glossary entries (case-insensitive title match) - the rules<->cards bridge."""
    export_rules_graph(graph, es)
    _write_card_nodes(graph, card_rows)

    keyword_rows = [
        {"oracle_id": c["oracle_id"], "keyword": kw}
        for c in card_rows for kw in (c.get("keywords") or [])
    ]
    _write(graph, "UNWIND $rows AS row "
                  "MATCH (c:Card {oracle_id: row.oracle_id}), (g:Glossary) "
                  "WHERE toLower(g.title) = toLower(row.keyword) "
                  "MERGE (c)-[:HAS_KEYWORD]->(g)",
           keyword_rows, "HAS_KEYWORD edges (combined)")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="wipe the graph(s) being rebuilt first for a clean rebuild")
    ap.add_argument("--graph", choices=[*GRAPH_NAMES, "all"], default="all", help="which graph(s) to (re)build")
    return ap


def _maybe_recreate(graph, recreate):
    if recreate:
        try:
            graph.delete()
        except Exception:
            pass  # graph didn't exist yet - nothing to delete


def run(args):
    es = es_client()
    which = list(GRAPH_NAMES) if args.graph == "all" else [args.graph]

    card_rows = _card_rows(es) if ("cards" in which or "combined" in which) else None

    if "rules" in which:
        print("Exporting rules graph...")
        g = get_graph("rules")
        _maybe_recreate(g, args.recreate)
        export_rules_graph(g, es)
    if "cards" in which:
        print("Exporting cards graph...")
        g = get_graph("cards")
        _maybe_recreate(g, args.recreate)
        export_card_attributes(g, card_rows)
    if "combined" in which:
        print("Exporting combined graph...")
        g = get_graph("combined")
        _maybe_recreate(g, args.recreate)
        export_combined(g, es, card_rows)
    print("Done.")


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
