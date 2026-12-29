# Query slice design

First query slice for the code-search app in `apps/app`. Ingest stays a full rebuild. Graph expansion, rewrite, and Neon wait until retrieve, rerank, answer, and citation check work on the user's test questions.

## Scope

Build:

1. Retrieve 50 chunks with Qdrant + Tantivy + reciprocal rank fusion
2. Rerank to 10 with `BAAI/bge-reranker-v2-m3`
3. Answer from those chunks with `SYSTEM_PROMPT.md`
4. Check that every `path:start-end` citation falls inside a supplied chunk
5. If the check fails, ask the LLM once more
6. If the retry still fails, return the answer and flag the claim as unverified
7. Run those steps as a LangGraph

Do not build in this slice:

- Query rewrite
- Graph expansion
- Neon manifest or edges
- Incremental ingest
- Eval harness

Keep the current 17-language walker.

## Current state

- Ingest: walk, chunk, summarize, embed, store. Each run rebuilds `apps/app/data/qdrant` and `apps/app/data/tantivy`.
- Query: retrieve top 5, then answer. No rerank, no citation check, no LangGraph.
- Embeddings: local `nomic-ai/nomic-embed-text-v1.5`, 768-d.
- Answers: `GEN_PROVIDER` selects Gemini or Ollama.

## Query flow

```
question
  -> retrieve   Qdrant code + Qdrant summary + Tantivy -> RRF -> 50
  -> rerank     unload Nomic, score (question, code), keep 10
  -> answer     SYSTEM_PROMPT.md + 10 chunks
  -> check      citations inside supplied chunks
                  pass: return
                  fail: answer once more, check again
                  fail again: return answer, flag unverified
```

LangGraph runs these nodes in that order. Each node is a small function.

## Retrieve

Reuse the current three searches. Raise the candidate count so RRF can return 50. Keep identifier splitting and the symbol boost.

## Rerank

Load `BAAI/bge-reranker-v2-m3` through FlagEmbedding, which is already a dependency. Score each pair `(question, chunk code)`. Keep the top 10. Unload the embedding model before loading the reranker. Unload the reranker before the answer LLM if memory requires it.

## Answer

Keep `SYSTEM_PROMPT.md`. Pass the 10 reranked chunks. The model must cite `path:start_line-end_line`.

## Citation check

Parse citations of the form `path:start-end` or `path:start_line-end_line`. A citation is valid only when some supplied chunk has the same path and a line range that contains the cited range.

On the first failure, call the answer node again with the same chunks and a short note that the previous citations were invalid. On the second failure, return the answer with an unverified flag. Do not drop the answer.

## Files

- `query/query.py`: retrieve 50
- `query/rerank.py`: cross-encoder top 10
- `query/answer.py`: answer from supplied chunks
- `query/check.py`: citation check
- `query/graph.py`: LangGraph wiring
- `main.py`: `query` prints retrieved or reranked hits; `answer` runs the graph

## Success

On the stored index, a test question returns 10 reranked chunks, an answer with citations, and either a pass or an unverified flag. Existing ingest commands stay the same.

## Later

After this slice works on the user's test questions: Neon edges, one-hop expand, rewrite, incremental ingest, eval.
