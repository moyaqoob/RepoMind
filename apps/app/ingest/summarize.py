"""Write a short summary for each chunk.

Uses Gemini or the local Ollama model, depending on GEN_PROVIDER. The summary
is the meaning of the function. Later it gets its own embedding, separate from
the raw code vector.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from dotenv import load_dotenv
from google import genai
from google.genai import types

from ingest.chunk import chunk_repo

MAX_RETRIES = 5
SYSTEM = """You summarize one function for a code search index.
Write one sentence: what it does, plus any writes, deletes or network calls.
Use words a developer would search for.
Mention only behavior visible in the code."""


def gen_provider() -> str:
    load_dotenv()
    provider = os.environ.get("GEN_PROVIDER", "").strip().lower()
    if provider in {"gemini", "ollama"}:
        return provider
    model = os.environ.get("GEN_MODEL", "gemini-3.8-flash")
    return "gemini" if model.startswith("gemini") else "ollama"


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
            "connection",
            "temporarily",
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


def gemini_generate(system: str, user: str) -> str:
    client = gemini_client()
    model = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        try:
            result = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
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


def ollama_chat(system: str, user: str) -> str:
    load_dotenv()
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.environ.get("GEN_MODEL", "qwen2.5-coder:3b")
    payload = json.dumps(
        {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
    ).encode()
    delay = 1.0
    for attempt in range(MAX_RETRIES):
        request = urllib.request.Request(
            f"{host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read().decode())
            return ((data.get("message") or {}).get("content") or "").strip()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if not _is_retryable(exc) or attempt == MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2
    return ""


def unload_ollama() -> None:
    if gen_provider() != "ollama":
        return
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.environ.get("GEN_MODEL", "qwen2.5-coder:3b")
    payload = json.dumps({"model": model, "keep_alive": 0}).encode()
    request = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(request, timeout=30).read()
    except urllib.error.URLError:
        return


def generate(system: str, user: str) -> str:
    if gen_provider() == "gemini":
        return gemini_generate(system, user)
    return ollama_chat(system, user)


def summarize_code(chunk: dict) -> str:
    return generate(SYSTEM, chunk["code"])


def summarize_chunks(chunks: list[dict]) -> list[dict]:
    load_dotenv()
    summarized = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"summarizing {i}/{len(chunks)} {chunk['symbol']}", flush=True)
        item = dict(chunk)
        item["summary"] = summarize_code(chunk)
        summarized.append(item)
        print(f"summarized {i}/{len(chunks)}", flush=True)
    unload_ollama()
    return summarized


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    chunks = summarize_chunks(chunk_repo(root))
    for chunk in chunks[:5]:
        print(f"{chunk['symbol']}: {chunk['summary']}")
    print(f"{len(chunks)} summaries")


if __name__ == "__main__":
    main()
