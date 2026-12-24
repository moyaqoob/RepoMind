"""Split source files into retrieval chunks.

Uses tree-sitter so this works across languages. One chunk per function or
method, with decorators kept. Leftover module-level code becomes its own chunk.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from tree_sitter_language_pack import Pack

from ingest.walk import walk_repo

FUNCTION_TYPES = {
    "function_definition",
    "function_declaration",
    "function_item",
    "method_definition",
    "method_declaration",
    "method",
    "singleton_method",
    "constructor_declaration",
    "constructor_definition",
}

DECORATOR_TYPES = {
    "decorator",
    "decorator_list",
    "attribute",
    "attribute_item",
    "annotation",
    "marker_annotation",
}

NAME_TYPES = {
    "identifier",
    "property_identifier",
    "field_identifier",
    "type_identifier",
}


def _name(node) -> str:
    named = node.child_by_field_name("name")
    if named is not None:
        return named.text.decode("utf8", "replace")
    for child in node.children:
        if child.type in NAME_TYPES:
            return child.text.decode("utf8", "replace")
    return "<anonymous>"


def _chunk_node(node):
    parent = node.parent
    if parent is not None and parent.type == "decorated_definition":
        return parent
    start = node
    prev = node.prev_named_sibling
    while prev is not None and prev.type in DECORATOR_TYPES:
        start = prev
        prev = prev.prev_named_sibling
    return start


def _make_chunk(path: Path, symbol: str, start: int, end: int, code: str) -> dict:
    digest = hashlib.sha256(code.encode("utf8")).hexdigest()
    return {
        "id": hashlib.sha256(f"{path}:{symbol}:{start}".encode()).hexdigest()[:16],
        "path": str(path),
        "symbol": symbol,
        "start_line": start,
        "end_line": end,
        "code": code,
        "content_hash": digest,
    }


def chunk_file(path: Path, language: str, pack: Pack) -> list[dict]:
    source = path.read_bytes()
    tree = pack.parser(language).parse(source)
    chunks: list[dict] = []
    covered: set[int] = set()

    def visit(node) -> None:
        if node.type in FUNCTION_TYPES:
            piece = _chunk_node(node)
            code = piece.text.decode("utf8", "replace")
            start = piece.start_point.row + 1
            end = piece.end_point.row + 1
            chunks.append(_make_chunk(path, _name(node), start, end, code))
            covered.update(range(start, end + 1))
            return
        for child in node.children:
            visit(child)

    visit(tree.root_node)

    lines = source.decode("utf8", "replace").splitlines()
    if not chunks and source.strip():
        return [_make_chunk(path, path.name, 1, max(len(lines), 1), source.decode("utf8", "replace"))]

    leftover_lines = [
        (i, line) for i, line in enumerate(lines, start=1) if i not in covered
    ]
    leftover_text = "\n".join(line for _, line in leftover_lines).strip()
    if leftover_text:
        start = leftover_lines[0][0]
        end = leftover_lines[-1][0]
        chunks.append(_make_chunk(path, "<module>", start, end, leftover_text))
    return chunks


def chunk_repo(root: str | Path) -> list[dict]:
    pack = Pack.new()
    chunks: list[dict] = []
    for path, language in walk_repo(root):
        try:
            chunks.extend(chunk_file(path, language, pack))
        except Exception:
            continue
    return chunks


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    chunks = chunk_repo(root)
    for chunk in chunks:
        print(f"{chunk['symbol']:24} {chunk['path']}:{chunk['start_line']}-{chunk['end_line']}")
    print(f"{len(chunks)} chunks")


if __name__ == "__main__":
    main()
