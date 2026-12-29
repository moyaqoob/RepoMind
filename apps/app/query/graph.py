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
