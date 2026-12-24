"""Answer a question with retrieved chunks and the system prompt.

Query finds the top chunks. Gemini then answers from those chunks only.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import time

from google import genai
from google.genai import types

from ingest.summarize import _is_retryable, gemini_client, retry_wait
from query.query import search

PROMPT_PATH = Path(__file__).resolve().parent.parent / "SYSTEM_PROMPT.md"


def _format_chunks(chunks: list[dict]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(
            "\n".join(
                [
                    f"{chunk['path']}:{chunk['start_line']}-{chunk['end_line']} {chunk['symbol']}",
                    chunk.get("summary", ""),
                    chunk["code"],
                ]
            )
        )
    return "\n\n".join(blocks)


def answer(question: str, top_k: int = 5) -> str:
    chunks = search(question, top_k=top_k)
    prompt = (
        PROMPT_PATH.read_text(encoding="utf8")
        .replace("{question}", question)
        .replace("{chunks}", _format_chunks(chunks))
    )
    client = gemini_client()
    delay = 1.0
    for attempt in range(5):
        try:
            result = client.models.generate_content(
                model=os.environ.get("GEN_MODEL", "gemini-3.8-flash"),
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )
            return (result.text or "").strip()
        except Exception as exc:
            if not _is_retryable(exc) or attempt == 4:
                raise
            time.sleep(retry_wait(exc, delay))
            delay *= 2
    return ""


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How does fit learn embeddings?"
    print(answer(question))


if __name__ == "__main__":
    main()
