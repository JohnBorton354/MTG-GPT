"""Index the Comprehensive Rules.

    python -m mtg_rag.ingest_rules --file "data/MagicCompRules 20260619.txt" --recreate
"""
import argparse
import re

from elasticsearch import helpers

from .config import RULES_INDEX
from .embed import embed_docs
from .es import RULES_MAPPING, client, create_index
from .parse_rules import embedding_text, load_text, parse


def doc_id(rec):
    if rec["kind"] == "rule":
        return f"rule:{rec['rule_id']}"
    return "gloss:" + re.sub(r"[^a-z0-9]+", "-", rec["title"].lower()).strip("-")


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="Comprehensive Rules .txt from magic.wizards.com/en/rules")
    ap.add_argument("--recreate", action="store_true", help="drop and rebuild the index")
    return ap


def run(args):
    rules, glossary = parse(load_text(args.file))
    records = rules + glossary
    print(f"Parsed {len(rules)} rules and {len(glossary)} glossary entries "
          f"(effective {records[0].get('effective_date') if records else '?'})")
    if len(rules) < 1000:
        print("WARNING: fewer rules than expected; check the file is the official TXT.")

    vectors = embed_docs([embedding_text(r) for r in records])
    es = client()
    create_index(es, RULES_INDEX, RULES_MAPPING, recreate=args.recreate)
    actions = (
        {"_index": RULES_INDEX, "_id": doc_id(r), "_source": {**r, "vector": v}}
        for r, v in zip(records, vectors)
    )
    ok, errors = helpers.bulk(es, actions, raise_on_error=False)
    es.indices.refresh(index=RULES_INDEX)
    print(f"Indexed {ok} docs into '{RULES_INDEX}'" + (f", {len(errors)} errors" if errors else ""))


def main():
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
