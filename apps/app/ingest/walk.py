"""Find source files in a repo that tree-sitter can parse.

Walks the tree, skips .git, virtualenvs, and build output, and keeps a file
only when its path maps to a known language. Prints path and language.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from tree_sitter_language_pack import detect_language_from_path

LANGUAGES = {
    "python",
    "javascript",
    "typescript",
    "tsx",
    "rust",
    "go",
    "java",
    "c",
    "cpp",
    "csharp",
    "ruby",
    "php",
    "kotlin",
    "swift",
    "scala",
    "lua",
    "bash",
}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "target",
    "__pycache__",
    ".turbo",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "data",
}


def walk_repo(root: str | Path) -> list[tuple[Path, str]]:
    root = Path(root)
    found: list[tuple[Path, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            language = detect_language_from_path(str(path))
            if language in LANGUAGES:
                found.append((path, language))
    found.sort(key=lambda item: str(item[0]).lower())
    return found


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    files = walk_repo(root)
    for path, language in files:
        print(f"{language:16} {path}")
    print(f"{len(files)} files")


if __name__ == "__main__":
    main()
