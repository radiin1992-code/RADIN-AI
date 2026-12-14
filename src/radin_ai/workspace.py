"""Read-only project inspection and reviewable patch proposals.

This module intentionally does not apply patches or execute generated code.
"""

from __future__ import annotations

import difflib
from pathlib import Path

IGNORED = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"}
TEXT_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".json",
    ".md", ".txt", ".toml", ".yaml", ".yml", ".sh", ".lua", ".rs",
    ".go", ".java", ".kt", ".swift", ".c", ".h", ".cpp", ".cs",
}


def list_project_files(root: str | Path, limit: int = 300) -> list[str]:
    """List supported text files beneath root without traversing common bulky dirs."""
    base = Path(root).resolve()
    found: list[str] = []
    for path in sorted(base.rglob("*")):
        if any(part in IGNORED for part in path.relative_to(base).parts):
            continue
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            found.append(path.relative_to(base).as_posix())
            if len(found) >= limit:
                break
    return found


def read_project_file(root: str | Path, relative_path: str, max_bytes: int = 200_000) -> str:
    """Read a project text file while preventing path traversal and oversized reads."""
    base = Path(root).resolve()
    target = (base / relative_path).resolve()
    if target != base and base not in target.parents:
        raise ValueError("Path must stay inside the project directory")
    if target.suffix.lower() not in TEXT_SUFFIXES:
        raise ValueError("Unsupported text-file type")
    if not target.is_file():
        raise FileNotFoundError(relative_path)
    if target.stat().st_size > max_bytes:
        raise ValueError("File exceeds the configured read limit")
    return target.read_text(encoding="utf-8")


def propose_patch(relative_path: str, old_text: str, new_text: str) -> str:
    """Return a unified diff for human review; never writes to disk."""
    return "".join(difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{relative_path}",
        tofile=f"b/{relative_path}",
    ))
