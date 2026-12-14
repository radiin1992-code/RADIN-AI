"""Safe project inspection and explicit, reviewable text-file patch operations.

Generated code is never executed by this module.
"""

from __future__ import annotations

import difflib
from pathlib import Path

IGNORED = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".next", "dist", "build", "checkpoints"}
SECRET_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519", "credentials.json", "secrets.json"}


def _is_sensitive_name(name: str) -> bool:
    lowered = name.casefold()
    return (lowered in SECRET_NAMES or lowered.startswith(".env.")
            or lowered.startswith("id_rsa.") or lowered.startswith("id_ed25519."))


def _has_symlink_component(base: Path, candidate: Path) -> bool:
    """Return whether any lexical component between base and candidate is a symlink."""
    try:
        relative = candidate.relative_to(base)
    except ValueError:
        return True
    current = base
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return True
    return False
TEXT_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".json",
    ".md", ".txt", ".toml", ".yaml", ".yml", ".sh", ".lua", ".rs",
    ".go", ".java", ".kt", ".swift", ".c", ".h", ".cpp", ".cs",
}


def list_project_files(root: str | Path, limit: int = 300) -> list[str]:
    """List supported text files beneath root without traversing common bulky dirs."""
    if limit < 1:
        raise ValueError("limit must be positive")
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(base)
    found: list[str] = []
    for path in sorted(base.rglob("*")):
        if any(part in IGNORED for part in path.relative_to(base).parts):
            continue
        if _has_symlink_component(base, path):
            continue
        if _is_sensitive_name(path.name):
            continue
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            resolved = path.resolve()
            if resolved != base and base not in resolved.parents:
                continue
            found.append(path.relative_to(base).as_posix())
            if len(found) >= limit:
                break
    return found


def read_project_file(root: str | Path, relative_path: str, max_bytes: int = 200_000) -> str:
    """Read a project text file while preventing path traversal and oversized reads."""
    if max_bytes < 0:
        raise ValueError("max_bytes cannot be negative")
    base = Path(root).resolve()
    unresolved = base / relative_path
    if _is_sensitive_name(unresolved.name):
        raise ValueError("Sensitive file paths cannot be read")
    if _has_symlink_component(base, unresolved):
        raise ValueError("Symbolic-link paths cannot be read")
    target = unresolved.resolve()
    if _is_sensitive_name(target.name):
        raise ValueError("Sensitive file paths cannot be read")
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


def search_project(root: str | Path, query: str, max_results: int = 20) -> list[dict]:
    """Rank matching source lines for focused project context retrieval."""
    terms = [term.casefold() for term in query.split() if term.strip()]
    if not terms:
        return []
    if max_results < 1:
        raise ValueError("max_results must be positive")
    results = []
    for relative in list_project_files(root):
        try:
            content = read_project_file(root, relative)
        except (OSError, UnicodeError, ValueError):
            continue
        for line_number, line in enumerate(content.splitlines(), start=1):
            lowered = line.casefold()
            score = sum(lowered.count(term) for term in terms)
            if score:
                results.append({
                    "path": relative,
                    "line": line_number,
                    "score": score,
                    "text": line[:500],
                })
    results.sort(key=lambda item: (-item["score"], item["path"], item["line"]))
    return results[:max_results]


def build_project_context(root: str | Path, query: str, max_files: int = 8,
                          max_chars: int = 24000) -> str:
    """Build bounded, line-numbered context from the most relevant project files."""
    if max_files < 1 or max_chars < 1:
        raise ValueError("Context limits must be positive")
    matches = search_project(root, query, max_results=max_files * 8)
    selected = []
    seen = set()
    for match in matches:
        if match["path"] not in seen:
            selected.append(match["path"])
            seen.add(match["path"])
        if len(selected) >= max_files:
            break
    sections = []
    remaining = max_chars
    for relative in selected:
        content = read_project_file(root, relative)
        numbered = "\n".join(
            f"{index}: {line}" for index, line in enumerate(content.splitlines(), start=1)
        )
        section = f"### {relative}\n{numbered}\n"
        if len(section) > remaining:
            section = section[:remaining]
        sections.append(section)
        remaining -= len(section)
        if remaining <= 0:
            break
    return "\n".join(sections)


def propose_file_change(root: str | Path, relative_path: str, new_text: str,
                        max_bytes: int = 200_000) -> str:
    """Create a review-only diff for an existing supported project file."""
    if "\x00" in new_text:
        raise ValueError("New file content cannot contain NUL bytes")
    if len(new_text.encode("utf-8")) > max_bytes:
        raise ValueError("Proposed file exceeds the configured size limit")
    old_text = read_project_file(root, relative_path, max_bytes=max_bytes)
    return propose_patch(relative_path, old_text, new_text)



def apply_file_change(root: str | Path, relative_path: str, new_text: str,
                      expected_sha256: str, confirmed: bool = False,
                      max_bytes: int = 200_000) -> dict:
    """Apply one reviewed replacement only after explicit confirmation and hash check.

    A content-addressed backup is written before the atomic replacement. No commands
    are executed and no new files are created by this operation.
    """
    import hashlib
    import os
    import tempfile

    if not confirmed:
        raise PermissionError("Explicit confirmation is required to apply a file change")
    if len(expected_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in expected_sha256.lower()):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal SHA-256")
    if "\x00" in new_text:
        raise ValueError("New file content cannot contain NUL bytes")
    encoded = new_text.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError("Proposed file exceeds the configured size limit")

    base = Path(root).resolve()
    unresolved = base / relative_path
    if _is_sensitive_name(unresolved.name):
        raise ValueError("Sensitive file paths cannot be modified")
    if _has_symlink_component(base, unresolved):
        raise ValueError("Symbolic-link targets cannot be modified")
    target = unresolved.resolve()
    if target == base or base not in target.parents:
        raise ValueError("Path must stay inside the project directory")
    if target.suffix.lower() not in TEXT_SUFFIXES or not target.is_file():
        raise ValueError("Target must be an existing supported text file")
    current = target.read_bytes()
    actual_hash = hashlib.sha256(current).hexdigest()
    if actual_hash != expected_sha256.lower():
        raise RuntimeError("File changed since review; refusing to overwrite it")
    backup_root = base / ".radin-backups"
    if backup_root.is_symlink():
        raise ValueError("Backup directory cannot be a symlink")
    backup_root.mkdir(exist_ok=True)
    if backup_root.resolve().parent != base:
        raise ValueError("Backup directory must remain inside the project root")
    backup_name = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:16] + "." + actual_hash[:16] + ".bak"
    backup = backup_root / backup_name
    if backup.is_symlink():
        raise ValueError("Backup target cannot be a symlink")
    if backup.exists():
        if hashlib.sha256(backup.read_bytes()).hexdigest() != actual_hash:
            raise RuntimeError("Existing backup does not match the reviewed original file")
    else:
        backup.write_bytes(current)

    descriptor, temporary_name = tempfile.mkstemp(prefix=".radin-", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": relative_path,
        "backup": backup.relative_to(base).as_posix(),
        "previous_sha256": actual_hash,
        "new_sha256": hashlib.sha256(encoded).hexdigest(),
    }
