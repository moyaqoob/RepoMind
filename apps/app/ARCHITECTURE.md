# App architecture

Code search over a repository. Two halves: **ingest** and **query**. This document covers ingest through Qdrant. Tantivy and query come after that.

## Two halves

| Half | Job |
| --- | --- |
| Ingest | Read a repo, chunk the code, summarize and embed each chunk, store vectors in Qdrant. |
| Query | Take a text query, search Qdrant and Tantivy, return matches. Not built yet. |

## Ingest map

```
repo
  -> walk.py          find source files in 17 languages
  -> chunk.py         tree-sitter chunks
  -> summarize        Gemini writes a short summary per chunk
  -> embed.py         two vectors per chunk: code, summary
  -> store.py         Qdrant local mode
```

Tantivy is the lexical index for query. It is not part of this ingest stop.

## 17 languages

Open-source tree-sitter grammars via `tree-sitter-language-pack`:

`python` `javascript` `typescript` `tsx` `rust` `go` `java` `c` `cpp` `csharp` `ruby` `php` `kotlin` `swift` `scala` `lua` `bash`

`walk.py` keeps a file only when its path maps to one of these languages. It skips `.git`, virtualenvs, `node_modules`, and build output.

## Chunking strategy

Chosen strategy: **one chunk per function or method**, including decorators.

Why: a function is a natural retrieval unit. It is small enough to embed, and the symbol name is useful later.

Each chunk:

```
{id, path, symbol, start_line, end_line, code, content_hash}
```

Also keep **module-level leftover** (imports, constants, top-level statements) as its own chunk so that code is not dropped. Files with no functions become one file-level chunk.

## Gemini

Config in `.env`:

- `GEMINI_API_KEY`
- `GEN_MODEL=gemini-3.8-flash`
- `EMBED_MODEL=gemini-embedding-2`

Two Gemini uses per chunk:

1. **Summarize** the chunk with `gemini-3.8-flash`.
2. **Embed** twice with `gemini-embedding-2`:
   - code vector
   - summary vector

`gemini-embedding-2` needs each input wrapped in its own `Content` object, or a batch collapses into one vector. Retry with backoff on 429.

Document text for code retrieval:

```
title: {symbol} | text: {code or summary}
```

## Qdrant

Local mode, no Docker. One point per chunk.

Payload: `id`, `path`, `symbol`, `start_line`, `end_line`, `code`, `summary`, `content_hash`.

Named vectors on the same point:

- `code` — embedding of the source
- `summary` — embedding of the Gemini summary

Stop here. Do not build query, Tantivy, reranker, graph, or chat until the next prompt.

## Tantivy (later, query only)

Tantivy is a word-matching search engine (BM25). At query time a text query will search two indexes:

1. **Qdrant** — semantic match on the code and summary vectors
2. **Tantivy** — keyword match on code and symbol names

That merge is query work. Ingest only needs to leave Qdrant filled.

## Already built

| File | Status |
| --- | --- |
| `walk.py` | Done. Walks a repo and detects language. Still needs the 17-language allowlist. |
| `chunk.py` | Done for function/method chunks. Still needs leftover and file-level chunks. |
| `embed.py` | Done for code vectors only. Still needs summaries and the second vector. |
| `store.py` | Not started. |

## Next work, up to Qdrant

1. Restrict `walk.py` to the 17 languages.
2. Extend `chunk.py` with leftover and file-level chunks.
3. Add Gemini summaries.
4. Embed both code and summary.
5. Write `store.py` and save both vectors in Qdrant local mode.
6. Run ingest on a small repo and show the stored point count.

## Out of scope until the next prompt

Query, Tantivy indexing/search, reranker, graph, LangGraph, chat.
