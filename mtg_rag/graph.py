"""FalkorDB client - the Cypher-compatible graph database backing the Graph tabs.

Mirrors es.py's role for Elasticsearch: a thin client() + graph-handle accessor, no mapping to
define up front (Cypher/FalkorDB is schema-optional - node labels and relationship types are
just written directly by export_graph.py, nothing here declares them in advance).

One Redis instance, three named graphs (FalkorDB is multi-graph per instance) - see
export_graph.py's module docstring for why there are three instead of one.
"""
from falkordb import FalkorDB

from .config import FALKORDB_HOST, FALKORDB_PORT, GRAPH_NAMES


def client():
    return FalkorDB(host=FALKORDB_HOST, port=FALKORDB_PORT)


def get_graph(which: str, db=None):
    """which: one of GRAPH_NAMES's keys ("rules", "cards", "combined")."""
    if which not in GRAPH_NAMES:
        raise ValueError(f"unknown graph {which!r}, must be one of {sorted(GRAPH_NAMES)}")
    db = db or client()
    return db.select_graph(GRAPH_NAMES[which])
