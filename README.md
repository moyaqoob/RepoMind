# RepoMind

A monorepo for small, from-scratch AI engineering projects.

## Projects

| Project | Path | What it is |
| --- | --- | --- |
| simple-embedding | [`projects/simple-embedding`](projects/simple-embedding) | Word embeddings from scratch: PPMI co-occurrence + SVD, cosine similarity, semantic search (Python, NumPy only). |

## Layout

```
RepoMind/
├── README.md            # this file
└── projects/
    └── simple-embedding/  # standalone project: own pyproject.toml, README, tests (.venv not committed)
```

Each project under `projects/` is self-contained: its own dependencies, tests, README and commands. There is no shared build tooling yet; add it only when a second project actually needs it.

## Working on a project

```bash
cd projects/simple-embedding
uv venv
uv pip install -e . pytest
.venv\Scripts\python -m pytest -q          # Windows
# .venv/bin/python -m pytest -q            # macOS / Linux
```

## Adding a project

1. Create `projects/<name>/` with its own `README.md`, dependency manifest and tests.
2. Add a row to the **Projects** table above.
3. Commit from the `RepoMind` root so the root `.gitignore` applies (`.venv/`, `node_modules/`, caches and build output stay out of git).
