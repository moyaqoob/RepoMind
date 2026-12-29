import inspect
import unittest

from query.check import check_citations, citations
from query.query import search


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


class RetrieveDefaultTest(unittest.TestCase):
    def test_search_default_top_k_is_50(self) -> None:
        default = inspect.signature(search).parameters["top_k"].default
        self.assertEqual(default, 50)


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


from query.answer import answer_chunks
from query.graph import run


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
            text = answer_chunks(
                "how does zector search", chunks, note="Cite only supplied chunks."
            )

        self.assertIn("def search", captured["user"])
        self.assertIn("how does zector search", captured["user"])
        self.assertIn("Cite only supplied chunks.", captured["user"])
        self.assertIn("408-459", text)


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


if __name__ == "__main__":
    unittest.main()