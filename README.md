# RepoMind

A bun + Turborepo monorepo for small, from-scratch AI engineering projects. Packages can be Python, Rust, or TypeScript. Turbo runs the same root commands for every language; each package wraps its own toolchain in `package.json` scripts.

## Packages

| Package | Path | Language | What it is |
| --- | --- | --- | --- |
| `@repomind/simple-embedding` | [`packages/simple-embedding`](packages/simple-embedding) | Python | Word embeddings from scratch: PPMI co-occurrence + SVD, cosine similarity, semantic search (NumPy only). |

## Layout

```
RepoMind/
├── package.json         # bun workspaces + turbo scripts
├── turbo.json
├── apps/                # runnable apps (CLIs, UIs, servers)
└── packages/
    └── simple-embedding/
```

## Setup

Requires [bun](https://bun.sh/) 1.3+ and, for Python packages, [uv](https://docs.astral.sh/uv/). Rust packages need [cargo](https://rustup.rs/).

```bash
bun install
```

## Commands

From the repo root:

```bash
bun run build
bun run test
bun run lint
bun run dev
```

Run one package:

```bash
bun run test --filter=@repomind/simple-embedding
bun run dev --filter=@repomind/simple-embedding
```

## Adding a package

Create `packages/<name>/` or `apps/<name>/` with the language manifest **and** a `package.json` so Turbo can see it. Use the same script names: `build`, `test`, `lint`, `dev`. Omit a script if that task does not apply.

**Python**

```json
{
  "name": "@repomind/<name>",
  "private": true,
  "scripts": {
    "build": "uv build",
    "test": "uv run pytest -q",
    "dev": "uv run python -m <module>",
    "lint": "uv run python -m compileall -q src tests"
  }
}
```

**Rust**

```json
{
  "name": "@repomind/<name>",
  "private": true,
  "scripts": {
    "build": "cargo build",
    "test": "cargo test",
    "dev": "cargo run",
    "lint": "cargo clippy --all-targets -- -D warnings"
  }
}
```

**TypeScript**

```json
{
  "name": "@repomind/<name>",
  "private": true,
  "type": "module",
  "scripts": {
    "build": "tsc --noEmit",
    "test": "bun test",
    "dev": "bun run src/index.ts",
    "lint": "tsc --noEmit",
    "check-types": "tsc --noEmit"
  }
}
```

Then add a row to the **Packages** table and run `bun install` from the repo root.
