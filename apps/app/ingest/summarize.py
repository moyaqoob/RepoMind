"""Write a short Gemini summary for each chunk.

The summary is the meaning of the function. Later it gets its own embedding,
separate from the raw code vector.
"""

from __future__ import annotations

import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest.chunk import chunk_repo

MAX_RETRIES = 5


def _is_retryable(exc: Exception) -> bool:
    text = str(exc).lower()
    if "per day" in text or "per_day" in text:
        return False
    return any(
        token in text
        for token in (
            "429",
            "503",
            "resource_exhausted",
            "unavailable",
            "rate",
            "timeout",
            "timed out",
            "504",
            "deadline",
        )
    )


def retry_wait(exc: Exception, delay: float) -> float:
    match = re.search(r"retry in ([0-9.]+)s", str(exc), re.I)
    if match:
        return float(match.group(1)) + 1
    return delay


def gemini_client() -> genai.Client:
    load_dotenv()
    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(timeout=120_000),
    )


def summarize_code(client: genai.Client, model: str, chunk: dict) -> str:
    prompt = (
        "In two sentences, say what this code does. No preamble.\n\n"
        f"{chunk['code']}"
    )
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        try:
            result = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                ),
            )
            return (result.text or "").strip()
        except Exception as exc:
            if not _is_retryable(exc) or attempt == MAX_RETRIES - 1:
                raise
            time.sleep(retry_wait(exc, delay))
            delay *= 2
    return ""


def summarize_chunks(chunks: list[dict]) -> list[dict]:
    client = gemini_client()
    model = os.environ.get("GEN_MODEL", "gemini-3.8-flash")
    summarized = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"summarizing {i}/{len(chunks)} {chunk['symbol']}", flush=True)
        item = dict(chunk)
        item["summary"] = summarize_code(client, model, chunk)
        summarized.append(item)
        print(f"summarized {i}/{len(chunks)}", flush=True)
    return summarized


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    chunks = summarize_chunks(chunk_repo(root))
    for chunk in chunks[:5]:
        print(f"{chunk['symbol']}: {chunk['summary']}")
    print(f"{len(chunks)} summaries")


if __name__ == "__main__":
    main()
