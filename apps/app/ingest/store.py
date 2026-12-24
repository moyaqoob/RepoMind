"""Store chunks in Qdrant and Tantivy.

Qdrant keeps the two vectors. Tantivy keeps code and symbol text for word
matching. Identifier parts are split so camelCase and snake_case are searchable.
"""

from __future__ import annotations

import re
import shutil
import uuid
from pathlib import Path

import tantivy
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

DATA = Path(__file__).resolve().parent.parent / "data"
COLLECTION = "chunks"
RRF_K = 60


def split_identifiers(text: str) -> str:
    text = text.replace("_", " ")
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _schema() -> tantivy.Schema:
    builder = tantivy.SchemaBuilder()
    builder.add_text_field("id", stored=True, tokenizer_name="raw")
    builder.add_text_field("path", stored=True)
    builder.add_text_field("symbol", stored=True)
    builder.add_integer_field("start_line", stored=True)
    builder.add_integer_field("end_line", stored=True)
    builder.add_text_field("code", stored=True)
    builder.add_text_field("summary", stored=True)
    builder.add_text_field("search", stored=False)
    return builder.build()


def store_chunks(chunks: list[dict]) -> None:
    DATA.mkdir(exist_ok=True)
    dim = len(chunks[0]["code_embedding"])
    qdrant_dir = DATA / "qdrant"
    if qdrant_dir.exists():
        shutil.rmtree(qdrant_dir)
    qdrant = QdrantClient(path=str(qdrant_dir))
    qdrant.create_collection(
        COLLECTION,
        vectors_config={
            "code": VectorParams(size=dim, distance=Distance.COSINE),
            "summary": VectorParams(size=dim, distance=Distance.COSINE),
        },
    )
    qdrant.upsert(
        COLLECTION,
        points=[
            PointStruct(
                id=_point_id(chunk["id"]),
                vector={
                    "code": chunk["code_embedding"],
                    "summary": chunk["summary_embedding"],
                },
                payload={
                    "id": chunk["id"],
                    "path": chunk["path"],
                    "symbol": chunk["symbol"],
                    "start_line": chunk["start_line"],
                    "end_line": chunk["end_line"],
                    "code": chunk["code"],
                    "summary": chunk.get("summary", ""),
                    "content_hash": chunk["content_hash"],
                },
            )
            for chunk in chunks
        ],
    )

    tantivy_dir = DATA / "tantivy"
    if tantivy_dir.exists():
        shutil.rmtree(tantivy_dir)
    tantivy_dir.mkdir()
    index = tantivy.Index(_schema(), path=str(tantivy_dir))
    writer = index.writer()
    for chunk in chunks:
        symbol = chunk["symbol"]
        writer.add_document(
            tantivy.Document(
                id=chunk["id"],
                path=chunk["path"],
                symbol=symbol,
                start_line=chunk["start_line"],
                end_line=chunk["end_line"],
                code=chunk["code"],
                summary=chunk.get("summary", ""),
                search=" ".join(
                    [
                        symbol,
                        split_identifiers(symbol),
                        chunk["code"],
                        chunk.get("summary", ""),
                    ]
                ),
            )
        )
    writer.commit()
    writer.wait_merging_threads()
    qdrant.close()
