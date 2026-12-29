"""Check that answer citations fall inside the supplied chunks.

A citation looks like path:start-end. It is valid only when some chunk has
the same path and a line range that contains the cited range.
"""

from __future__ import annotations

import re

CITATION = re.compile(
    r"(?P<path>[A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+):(?P<start>\d+)-(?P<end>\d+)"
)


def _norm(path: str) -> str:
    return path.replace("\\", "/")


def citations(text: str) -> list[tuple[str, int, int]]:
    found = []
    for match in CITATION.finditer(text):
        found.append((match.group("path"), int(match.group("start")), int(match.group("end"))))
    return found


def check_citations(text: str, chunks: list[dict]) -> bool:
    found = citations(text)
    if not found:
        return False
    for path, start, end in found:
        if start > end:
            return False
        ok = False
        for chunk in chunks:
            if _norm(chunk["path"]) != _norm(path):
                continue
            if chunk["start_line"] <= start and end <= chunk["end_line"]:
                ok = True
                break
        if not ok:
            return False
    return True