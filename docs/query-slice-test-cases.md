# Query slice test cases

Review this in the morning. Automated tests live in `apps/app/test_query_slice.py` and `apps/app/test_summarize.py`. Live repo checks are listed separately and were not re-run after the final query code was written.

Run the automated tests from `apps/app`:

```bash
.venv/Scripts/python -m unittest test_query_slice test_summarize -v
```

Last automated run of `test_query_slice`: 9/9 passed. Those tests mock search, rerank, and the LLM. They do not embed a repo.

## Interrupted Task 4

Task 4 was **Rerank to 10**.

It was supposed to:

1. Add `apps/app/query/rerank.py`
2. Score each `(question, chunk code)` pair with `BAAI/bge-reranker-v2-m3`
3. Keep the top 10
4. Unload Nomic before loading the reranker
5. Add `RerankTest` with a fake scorer
6. Run one live rerank on the stored zector index

What happened:

- The first Task 4 coding run was aborted. `rerank.py` and `RerankTest` were already on disk.
- A resume run finished the unit test and one live zector rerank.
- The Task 4 **review** was then interrupted. That review never finished.

Live rerank notes from that resume run:

- First live attempt crashed in FlagEmbedding / transformers padding: `AttributeError: 'list' object has no attribute 'keys'`
- The same command succeeded on retry, in about 8 minutes on CPU
- It returned 10 hits, including `batch_search` in `zector.py`
- The `search` function itself was not in the top 10

## Automated query tests

File: `apps/app/test_query_slice.py`

### 1. Retrieve default is 50

- Name: `RetrieveDefaultTest.test_search_default_top_k_is_50`
- Checks: `search()` default `top_k` is `50`
- Does not: run Qdrant or Tantivy

### 2. Parse Windows and POSIX citations

- Name: `CitationCheckTest.test_parses_windows_and_posix_citations`
- Input: `See data\repos\zector\zector.py:408-459 and data/repos/zector/zector.py:410-412.`
- Expects both citations, with the original slash style kept

### 3. Citation inside the chunk is valid

- Name: `CitationCheckTest.test_valid_when_range_sits_inside_chunk`
- Chunk: `data\repos\zector\zector.py` lines 408-459
- Citation: `410-420`
- Expects: valid

### 4. Citation outside the chunk is invalid

- Name: `CitationCheckTest.test_invalid_when_range_is_outside_chunk`
- Same chunk, citation `1-20`
- Expects: invalid

### 5. Answer with no citation is invalid

- Name: `CitationCheckTest.test_invalid_when_answer_has_no_citation`
- Input: `Search walks the graph.`
- Expects: invalid

### 6. Rerank keeps the highest scores

- Name: `RerankTest.test_rerank_keeps_top_k_by_score`
- Fake scores: `low=0.1`, `high=0.9`, `mid=0.5`
- `top_k=2`
- Expects order: `high`, then `mid`
- Expects top score `0.9`
- Does not load `BAAI/bge-reranker-v2-m3`

### 7. Answer uses the system prompt and chunk code

- Name: `AnswerChunksTest.test_answer_chunks_sends_system_prompt_and_code`
- Mocks `generate()`
- Expects the prompt to contain the question, the function code, and the retry note
- Expects the fake answer to come back unchanged

### 8. Graph returns the answer when citations pass

- Name: `GraphTest.test_returns_answer_when_citations_pass`
- Mocks retrieve, rerank, and answer
- Fake answer cites `data\repos\zector\zector.py:408-459`
- Expects that citation in the result
- Expects no `UNVERIFIED` flag

### 9. Graph retries once, then flags unverified

- Name: `GraphTest.test_retries_once_then_flags_unverified`
- First fake answer cites lines `1-20`, which are outside the chunk
- Second fake answer still cites `1-20`
- Expects `answer_chunks` to be called twice
- Expects the result to start with `UNVERIFIED CITATIONS`
- Expects the bad citation to remain in the returned answer

## Automated summarize tests

File: `apps/app/test_summarize.py`

### 10. Summary call uses Ollama and the summary system prompt

- Name: `SummarizeCodeTest.test_summarize_code_uses_ollama_and_system_prompt`
- Mocks the Ollama HTTP call
- Expects URL `http://127.0.0.1:11434/api/chat`
- Expects model `qwen2.5-coder:3b`
- Expects the system message to be the summary prompt
- Expects the user message to contain the function code

### 11. Provider switch still allows Gemini

- Name: `SummarizeCodeTest.test_gen_provider_keeps_gemini_available`
- `GEN_PROVIDER=gemini` returns `gemini`
- `GEN_PROVIDER=ollama` returns `ollama`

## Live checks still to do on a repo

These use a real index. They were held until after the code was written.

From `apps/app`, after a repo is ingested:

```bash
.venv/Scripts/python main.py query how does zector search
.venv/Scripts/python main.py answer How does zector search?
```

Expect:

- `query` prints 10 lines: rerank score, symbol, `path:start-end`
- `answer` prints an answer with citations
- If citations fail twice, the first line is `UNVERIFIED CITATIONS`

Watch for:

- The FlagEmbedding padding crash from Task 4
- CPU rerank taking several minutes
- Whether the expected function is actually in the top 10
