"""Answer a question from supplied chunks and the system prompt.

The LangGraph answer node calls this. Gemini or Ollama answers from those
chunks only, depending on GEN_PROVIDER.
"""

from __future__ import annotations

import sys
from pathlib import Path

from ingest.summarize import generate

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


def answer_chunks(question: str, chunks: list[dict], note: str = "") -> str:
    prompt = (
        PROMPT_PATH.read_text(encoding="utf8")
        .replace("{question}", question)
        .replace("{chunks}", _format_chunks(chunks))
    )
    if note:
        prompt = prompt + "\n\n" + note
    return generate(
        "Follow the instructions in the user message exactly.",
        prompt,
    )


def answer(question: str) -> str:
    from query.graph import run

    return run(question)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How does zector search?"
    print(answer(question))


if __name__ == "__main__":
    main()
