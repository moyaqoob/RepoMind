# Query Slice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first query slice: retrieve 50, rerank to 10, answer, check citations, retry once, then flag unverified.

**Architecture:** Keep ingest as a full rebuild of local Qdrant and Tantivy. Query becomes a LangGraph of small functions. Rewrite, graph expansion, and Neon stay out of this slice.

**Tech Stack:** Python 3.13 venv at `apps/app/.venv`, Qdrant local, Tantivy, Nomic `nomic-ai/nomic-embed-text-v1.5`, FlagEmbedding `FlagReranker`, LangGraph, existing `generate()` for Gemini or Ollama, `unittest`.

## Global Constraints

- Work from `apps/app` with `.venv/Scripts/python`.
- Keep the current 17-language walker.
- Ingest stays a full rebuild of `apps/app/data/qdrant` and `apps/app/data/tantivy`.
- Retrieve 50 chunks with Qdrant + Tantivy + RRF.
- Rerank to 10 with `BAAI/bge-reranker-v2-m3`.
- Answer with `SYSTEM_PROMPT.md`. Citations use `path:start_line-end_line`.
- A citation is valid only when some supplied chunk has the same path and a line range that contains the cited range.
- First citation failure: answer once more. Second failure: return the answer and flag the claim as unverified. Do not drop the answer.
- Unload Nomic before loading the reranker. Unload the reranker before the answer LLM if memory requires it.
- Do not build rewrite, graph expansion, Neon, incremental ingest, or eval.
- Do not commit unless the user asks.
- Pin new dependencies only after an import check.
- Existing tests use `unittest`, not pytest.

## File map

- Modify: `apps/app/query/query.py` — default retrieve count becomes 50.
- Create: `apps/app/query/check.py` — parse and validate citations.
- Create: `apps/app/query/rerank.py` — cross-encoder top 10.
- Modify: `apps/app/query/answer.py` — answer from supplied chunks; optional retry note.
- Create: `apps/app/query/graph.py` — LangGraph wiring.
- Modify: `apps/app/main.py` — `query` prints reranked hits; `answer` runs the graph.
- Modify: `apps/app/pyproject.toml`, `apps/app/requirements.txt` — add pinned `langgraph`.
- Create: `apps/app/test_query_slice.py` — unittest coverage for retrieve default, citations, rerank order, retry/flag, graph wiring.

---

### Task 1: Pin LangGraph

**Files:**
- Modify: `apps/app/pyproject.toml`
- Modify: `apps/app/requirements.txt`

**Interfaces:**
- Consumes: none
- Produces: importable `langgraph.graph.StateGraph`, `START`, `END`

- [ ] **Step 1: Install LangGraph into the app venv**

Run from `apps/app`:

```bash
uv pip install langgraph
```

Expected: install finishes without error.

- [ ] **Step 2: Import-check and read the installed version**

```bash
.venv/Scripts/python -c "import langgraph; from langgraph.graph import StateGraph, START, END; print(langgraph.__version__)"
```

Expected: prints a version string, for example `0.6.x` or whatever `uv` installed. Write that exact version into the pin in the next step.

- [ ] **Step 3: Pin the imported version**

Add the printed version to both files. Example if the version is `0.6.11`:

`apps/app/requirements.txt`:

```
langgraph==0.6.11
```

`apps/app/pyproject.toml` dependencies list:

```
    "langgraph==0.6.11",
```

Use the version printed in Step 2. Do not guess.

- [ ] **Step 4: Re-import from the pinned env**

```bash
.venv/Scripts/python -c "from langgraph.graph import StateGraph, START, END; print('langgraph ok')"
```

Expected: `langgraph ok`

---

### Task 2: Retrieve 50

**Files:**
- Modify: `apps/app/query/query.py`
- Modify: `apps/app/test_query_slice.py`
- Test: `apps/app/test_query_slice.py`

**Interfaces:**
- Consumes: existing `search(query: str, top_k: int = 5) -> list[dict]`
- Produces: `search(query: str, top_k: int = 50) -> list[dict]`. Each hit still has `id`, `path`, `symbol`, `start_line`, `end_line`, `code`, `summary`, `rrf`.

- [ ] **Step 1: Write the failing test**

Create `apps/app/test_query_slice.py`:

```python
import inspect
import unittest

from query.query import search


class RetrieveDefaultTest(unittest.TestCase):
    def test_search_default_top_k_is_50(self) -> None:
        default = inspect.signature(search).parameters["top_k"].default
        self.assertEqual(default, 50)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test and confirm it fails**

```bash
.venv/Scripts/python -m unittest test_query_slice.RetrieveDefaultTest -v
```

Expected: FAIL, `5 != 50`.

- [ ] **Step 3: Change the default**

In `apps/app/query/query.py` change:

```python
def search(query: str, top_k: int = 5) -> list[dict]:
```

to:

```python
def search(query: str, top_k: int = 50) -> list[dict]:
```

Leave the three searches, identifier split, symbol boost, and RRF unchanged. `limit=top_k * 2` then asks each index for 100 candidates, which is enough to return 50.

Also change `query.py` `main()` so it still prints whatever `search()` returns. No other retrieve logic changes.

- [ ] **Step 4: Re-run the unit test**

```bash
.venv/Scripts/python -m unittest test_query_slice.RetrieveDefaultTest -v
```

Expected: PASS

- [ ] **Step 5: Live retrieve against the stored zector index**

```bash
.venv/Scripts/python -c "from query.query import search; hits = search('how does zector search'); print(len(hits)); print(hits[0]['symbol'], hits[0]['path'])"
```

Expected: first line `50` if the index has at least 50 chunks. Current zector index has 84, so this should print `50`. One of the top hits should still be a `zector.py` search function.

---

### Task 3: Citation check

**Files:**
- Create: `apps/app/query/check.py`
- Modify: `apps/app/test_query_slice.py`

**Interfaces:**
- Consumes: answer text and chunks with `path`, `start_line`, `end_line`
- Produces:
  - `citations(text: str) -> list[tuple[str, int, int]]`
  - `check_citations(text: str, chunks: list[dict]) -> bool`

- [ ] **Step 1: Write the failing tests**

Append to `apps/app/test_query_slice.py`:

```python
from query.check import check_citations, citations


CHUNKS = [
    {
        "path": r"data\repos\zector\zector.py",
        "start_line": 408,
        "end_line": 459,
        "symbol": "search",
        "code": "def search(...): ...",
        "summary": "Search the index.",
    }
]


class CitationCheckTest(unittest.TestCase):
    def test_parses_windows_and_posix_citations(self) -> None:
        text = r"See data\repos\zector\zector.py:408-459 and data/repos/zector/zector.py:410-412."
        found = citations(text)
        self.assertEqual(
            found,
            [
                (r"data\repos\zector\zector.py", 408, 459),
                ("data/repos/zector/zector.py", 410, 412),
            ],
        )

    def test_valid_when_range_sits_inside_chunk(self) -> None:
        text = r"Search is in data\repos\zector\zector.py:410-420."
        self.assertTrue(check_citations(text, CHUNKS))

    def test_invalid_when_range_is_outside_chunk(self) -> None:
        text = r"Search is in data\repos\zector\zector.py:1-20."
        self.assertFalse(check_citations(text, CHUNKS))

    def test_invalid_when_answer_has_no_citation(self) -> None:
        self.assertFalse(check_citations("Search walks the graph.", CHUNKS))
```

- [ ] **Step 2: Run the tests and confirm they fail**

```bash
.venv/Scripts/python -m unittest test_query_slice.CitationCheckTest -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'query.check'` or `cannot import name`.

- [ ] **Step 3: Write `query/check.py`**

```python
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
```

- [ ] **Step 4: Re-run the citation tests**

```bash
.venv/Scripts/python -m unittest test_query_slice.CitationCheckTest -v
```

Expected: PASS

---

### Task 4: Rerank to 10

**Files:**
- Create: `apps/app/query/rerank.py`
- Modify: `apps/app/test_query_slice.py`

**Interfaces:**
- Consumes: `question: str`, `chunks: list[dict]` with `code`
- Produces: `rerank(question: str, chunks: list[dict], top_k: int = 10) -> list[dict]`
- Also produces: `unload_reranker() -> None`

- [ ] **Step 1: Write the failing test with a fake scorer**

Append to `apps/app/test_query_slice.py`:

```python
from unittest.mock import patch

from query.rerank import rerank


class RerankTest(unittest.TestCase):
    def test_rerank_keeps_top_k_by_score(self) -> None:
        chunks = [
            {"id": "a", "code": "def low(): pass", "symbol": "low"},
            {"id": "b", "code": "def high(): pass", "symbol": "high"},
            {"id": "c", "code": "def mid(): pass", "symbol": "mid"},
        ]

        def fake_score(question: str, rows: list[dict]) -> list[float]:
            return [0.1, 0.9, 0.5]

        with patch("query.rerank.score_chunks", fake_score):
            ranked = rerank("high", chunks, top_k=2)

        self.assertEqual([row["id"] for row in ranked], ["b", "c"])
        self.assertEqual(ranked[0]["rerank"], 0.9)
```

- [ ] **Step 2: Run the test and confirm it fails**

```bash
.venv/Scripts/python -m unittest test_query_slice.RerankTest -v
```

Expected: FAIL, cannot import `query.rerank`.

- [ ] **Step 3: Write `query/rerank.py`**

```python
"""Rerank retrieved chunks with a cross-encoder.

Scores each (question, code) pair with BAAI/bge-reranker-v2-m3 and keeps
the top 10. Unload Nomic before the first score so both models are not
resident together.
"""

from __future__ import annotations

from FlagEmbedding import FlagReranker

from ingest.embed import unload_embed_model

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
_MODEL: FlagReranker | None = None


def _model() -> FlagReranker:
    global _MODEL
    if _MODEL is None:
        unload_embed_model()
        _MODEL = FlagReranker(MODEL_NAME, use_fp16=False)
    return _MODEL


def unload_reranker() -> None:
    global _MODEL
    _MODEL = None


def score_chunks(question: str, chunks: list[dict]) -> list[float]:
    pairs = [(question, chunk["code"]) for chunk in chunks]
    scores = _model().compute_score(pairs)
    if isinstance(scores, float):
        return [scores]
    return [float(score) for score in scores]


def rerank(question: str, chunks: list[dict], top_k: int = 10) -> list[dict]:
    if not chunks:
        return []
    scored = []
    for chunk, score in zip(chunks, score_chunks(question, chunks), strict=True):
        item = dict(chunk)
        item["rerank"] = score
        scored.append(item)
    scored.sort(key=lambda item: item["rerank"], reverse=True)
    return scored[:top_k]
```

- [ ] **Step 4: Re-run the rerank unit test**

```bash
.venv/Scripts/python -m unittest test_query_slice.RerankTest -v
```

Expected: PASS. This test does not download the model because `score_chunks` is patched.

- [ ] **Step 5: Live rerank on the stored index**

```bash
.venv/Scripts/python -c "from query.query import search; from query.rerank import rerank, unload_reranker; hits = rerank('how does zector search', search('how does zector search')); print(len(hits));
[print(f\"{h['rerank']:.4f} {h['symbol']} {h['path']}:{h['start_line']}-{h['end_line']}\") for h in hits]; unload_reranker()"
```

Expected: first line `10`. First download of `BAAI/bge-reranker-v2-m3` can take several minutes. A `zector.py` search function should appear in the 10.

---

### Task 5: Answer from supplied chunks

**Files:**
- Modify: `apps/app/query/answer.py`
- Modify: `apps/app/test_query_slice.py`

**Interfaces:**
- Consumes: `question: str`, `chunks: list[dict]`, optional `note: str = ""`
- Produces: `answer_chunks(question: str, chunks: list[dict], note: str = "") -> str`
- Keep `_format_chunks(chunks: list[dict]) -> str`

- [ ] **Step 1: Write the failing test**

Append to `apps/app/test_query_slice.py`:

```python
from query.answer import answer_chunks


class AnswerChunksTest(unittest.TestCase):
    def test_answer_chunks_sends_system_prompt_and_code(self) -> None:
        captured: dict = {}

        def fake_generate(system: str, user: str) -> str:
            captured["system"] = system
            captured["user"] = user
            return r"Search lives in data\repos\zector\zector.py:408-459."

        chunks = [
            {
                "path": r"data\repos\zector\zector.py",
                "start_line": 408,
                "end_line": 459,
                "symbol": "search",
                "summary": "Search the index.",
                "code": "def search(self, query): ...",
            }
        ]
        with patch("query.answer.generate", fake_generate):
            text = answer_chunks("how does zector search", chunks, note="Cite only supplied chunks.")

        self.assertIn("def search", captured["user"])
        self.assertIn("how does zector search", captured["user"])
        self.assertIn("Cite only supplied chunks.", captured["user"])
        self.assertIn("408-459", text)
```

- [ ] **Step 2: Run the test and confirm it fails**

```bash
.venv/Scripts/python -m unittest test_query_slice.AnswerChunksTest -v
```

Expected: FAIL, cannot import `answer_chunks`.

- [ ] **Step 3: Update `query/answer.py`**

Replace the file with:

```python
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
```

`answer()` will call the graph from Task 6. Until that file exists, only `answer_chunks` is used by tests.

- [ ] **Step 4: Re-run the answer unit test**

```bash
.venv/Scripts/python -m unittest test_query_slice.AnswerChunksTest -v
```

Expected: PASS

---

### Task 6: LangGraph with retry and unverified flag

**Files:**
- Create: `apps/app/query/graph.py`
- Modify: `apps/app/test_query_slice.py`

**Interfaces:**
- Consumes: `search()`, `rerank()`, `unload_reranker()`, `answer_chunks()`, `check_citations()`
- Produces: `run(question: str) -> str`
- Graph state keys: `question`, `chunks`, `answer`, `attempts`, `citations_ok`, `unverified`

- [ ] **Step 1: Write the failing graph tests**

Append to `apps/app/test_query_slice.py`:

```python
from query.graph import run


class GraphTest(unittest.TestCase):
    def test_returns_answer_when_citations_pass(self) -> None:
        chunks = [
            {
                "id": "1",
                "path": r"data\repos\zector\zector.py",
                "symbol": "search",
                "start_line": 408,
                "end_line": 459,
                "code": "def search(): pass",
                "summary": "Search.",
            }
        ]

        with patch("query.graph.search", return_value=chunks), patch(
            "query.graph.rerank", return_value=chunks
        ), patch("query.graph.unload_reranker"), patch(
            "query.graph.answer_chunks",
            return_value=r"See data\repos\zector\zector.py:408-459.",
        ):
            text = run("how does zector search")

        self.assertIn("408-459", text)
        self.assertNotIn("UNVERIFIED", text)

    def test_retries_once_then_flags_unverified(self) -> None:
        chunks = [
            {
                "id": "1",
                "path": r"data\repos\zector\zector.py",
                "symbol": "search",
                "start_line": 408,
                "end_line": 459,
                "code": "def search(): pass",
                "summary": "Search.",
            }
        ]
        answers = [
            r"See data\repos\zector\zector.py:1-20.",
            r"Still data\repos\zector\zector.py:1-20.",
        ]

        with patch("query.graph.search", return_value=chunks), patch(
            "query.graph.rerank", return_value=chunks
        ), patch("query.graph.unload_reranker"), patch(
            "query.graph.answer_chunks", side_effect=answers
        ) as mocked:
            text = run("how does zector search")

        self.assertEqual(mocked.call_count, 2)
        self.assertTrue(text.startswith("UNVERIFIED CITATIONS\n"))
        self.assertIn("1-20", text)
```

- [ ] **Step 2: Run the tests and confirm they fail**

```bash
.venv/Scripts/python -m unittest test_query_slice.GraphTest -v
```

Expected: FAIL, cannot import `query.graph`.

- [ ] **Step 3: Write `query/graph.py`**

```python
"""Run retrieve, rerank, answer, and citation check as a LangGraph.

The graph retries the answer once when citations are invalid. A second
failure returns the answer flagged as unverified.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from query.answer import answer_chunks
from query.check import check_citations
from query.query import search
from query.rerank import rerank, unload_reranker

RETRY_NOTE = (
    "The previous citations were invalid. Cite only path:start_line-end_line "
    "ranges that fall inside the supplied chunks."
)


class QueryState(TypedDict):
    question: str
    chunks: list[dict]
    answer: str
    attempts: int
    citations_ok: bool
    unverified: bool


def retrieve_node(state: QueryState) -> dict:
    return {"chunks": search(state["question"], top_k=50)}


def rerank_node(state: QueryState) -> dict:
    ranked = rerank(state["question"], state["chunks"], top_k=10)
    unload_reranker()
    return {"chunks": ranked}


def answer_node(state: QueryState) -> dict:
    note = RETRY_NOTE if state.get("attempts", 0) else ""
    text = answer_chunks(state["question"], state["chunks"], note=note)
    return {"answer": text, "attempts": state.get("attempts", 0) + 1}


def check_node(state: QueryState) -> dict:
    ok = check_citations(state["answer"], state["chunks"])
    unverified = (not ok) and state.get("attempts", 0) >= 2
    answer = state["answer"]
    if unverified:
        answer = "UNVERIFIED CITATIONS\n" + answer
    return {"citations_ok": ok, "unverified": unverified, "answer": answer}


def _after_check(state: QueryState) -> str:
    if state["citations_ok"] or state["attempts"] >= 2:
        return END
    return "answer"


def build_graph():
    graph = StateGraph(QueryState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("answer", answer_node)
    graph.add_node("check", check_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "answer")
    graph.add_edge("answer", "check")
    graph.add_conditional_edges("check", _after_check, {"answer": "answer", END: END})
    return graph.compile()


GRAPH = None


def run(question: str) -> str:
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    result = GRAPH.invoke(
        {
            "question": question,
            "chunks": [],
            "answer": "",
            "attempts": 0,
            "citations_ok": False,
            "unverified": False,
        }
    )
    return result["answer"]
```

- [ ] **Step 4: Re-run the graph tests**

```bash
.venv/Scripts/python -m unittest test_query_slice.GraphTest -v
```

Expected: PASS

- [ ] **Step 5: Run the whole unit file**

```bash
.venv/Scripts/python -m unittest test_query_slice -v
```

Expected: all tests PASS

---

### Task 7: Wire `main.py`

**Files:**
- Modify: `apps/app/main.py`
- Modify: `apps/app/query/query.py` `main()` default question if needed

**Interfaces:**
- Consumes: `search()`, `rerank()`, `run()`
- Produces: CLI
  - `python main.py query <question>` prints 10 reranked hits
  - `python main.py answer <question>` prints the graph answer

- [ ] **Step 1: Update `main.py`**

Replace the query and answer branches with:

```python
    if command == "query":
        from query.query import search
        from query.rerank import rerank, unload_reranker

        question = " ".join(rest) or "how does zector search"
        hits = rerank(question, search(question, top_k=50), top_k=10)
        unload_reranker()
        for hit in hits:
            print(
                f"{hit['rerank']:.4f}  {hit['symbol']:24} {hit['path']}:{hit['start_line']}-{hit['end_line']}"
            )
        return

    from query.graph import run

    question = " ".join(rest) or "How does zector search?"
    print(run(question))
```

Keep the ingest branch and usage text unchanged except the default questions may stay as they are if zector is the stored index. Use the zector defaults above.

- [ ] **Step 2: Compile-check**

```bash
.venv/Scripts/python -m compileall -q query main.py test_query_slice.py
```

Expected: no output, exit code 0.

- [ ] **Step 3: Live query command**

```bash
.venv/Scripts/python main.py query how does zector search
```

Expected: 10 lines, each with a rerank score, symbol, path, and line range.

- [ ] **Step 4: Live answer command**

```bash
.venv/Scripts/python main.py answer How does zector search?
```

Expected: an answer that cites `path:start-end`. If citations fail twice, the first line is `UNVERIFIED CITATIONS`. The command must return an answer either way.

---

## Self-review

- Spec retrieve 50: Task 2
- Spec rerank 10 with `BAAI/bge-reranker-v2-m3`: Task 4
- Spec answer with `SYSTEM_PROMPT.md`: Task 5
- Spec citation check, retry once, flag unverified: Tasks 3 and 6
- Spec LangGraph: Task 6
- Spec `main.py` query/answer split: Task 7
- Spec out of scope items are not tasked
- No TBD/TODO placeholders
- Function names stay `search`, `rerank`, `answer_chunks`, `check_citations`, `run`
