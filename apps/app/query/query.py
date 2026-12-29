"""Retrieve the top chunks for a text query.

Searches Qdrant code vectors, Qdrant summary vectors, and Tantivy words,
then merges the three rankings with reciprocal rank fusion.
"""

from __future__ import annotations

import sys

import tantivy
from qdrant_client import QdrantClient

from ingest.embed import embed_query
from ingest.store import COLLECTION, DATA, RRF_K, _schema, split_identifiers


def _payload(hit) -> dict:
    payload = dict(hit.payload or {})
    payload["score"] = hit.score
    return payload


def search(query: str, top_k: int = 50) -> list[dict]:
    vector = embed_query(query)
    qdrant = QdrantClient(path=str(DATA / "qdrant"))
    code_hits = qdrant.query_points(
        COLLECTION, query=vector, using="code", limit=top_k * 2, with_payload=True
    ).points
    summary_hits = qdrant.query_points(
        COLLECTION, query=vector, using="summary", limit=top_k * 2, with_payload=True
    ).points

    index = tantivy.Index(_schema(), path=str(DATA / "tantivy"))
    index.reload()
    searcher = index.searcher()
    parsed, _ = index.parse_query_lenient(
        split_identifiers(query),
        ["search", "symbol", "code"],
        field_boosts={"symbol": 2.0},
    )
    lexical = []
    for score, address in searcher.search(parsed, top_k * 2).hits:
        doc = searcher.doc(address)
        lexical.append(
            {
                "id": doc["id"][0],
                "path": doc["path"][0],
                "symbol": doc["symbol"][0],
                "start_line": doc["start_line"][0],
                "end_line": doc["end_line"][0],
                "code": doc["code"][0],
                "summary": doc["summary"][0],
                "score": score,
            }
        )

    ranks: dict[str, dict] = {}
    for hits in (
        [_payload(hit) for hit in code_hits],
        [_payload(hit) for hit in summary_hits],
        lexical,
    ):
        for rank, hit in enumerate(hits, start=1):
            item = ranks.setdefault(hit["id"], {**hit, "rrf": 0.0})
            item["rrf"] += 1.0 / (RRF_K + rank)
    qdrant.close()
    merged = sorted(ranks.values(), key=lambda item: item["rrf"], reverse=True)
    return merged[:top_k]


def main() -> None:
    query = " ".join(sys.argv[1:]) or "fit embeddings"
    for hit in search(query):
        print(f"{hit['rrf']:.4f}  {hit['symbol']:24} {hit['path']}:{hit['start_line']}-{hit['end_line']}")


if __name__ == "__main__":
    main()
