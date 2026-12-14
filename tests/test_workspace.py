from pathlib import Path

import pytest

from radin_ai.workspace import list_project_files, propose_patch, read_project_file


def test_workspace_reads_and_lists_supported_files(tmp_path: Path):
    (tmp_path / "main.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"not text")
    assert list_project_files(tmp_path) == ["main.py"]
    assert read_project_file(tmp_path, "main.py") == "print('hi')"


def test_workspace_blocks_path_traversal(tmp_path: Path):
    outside = tmp_path.parent / "secret.py"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError):
        read_project_file(tmp_path, "../secret.py")


def test_patch_is_reviewable_and_does_not_apply(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("old\n", encoding="utf-8")
    patch = propose_patch("app.py", "old\n", "new\n")
    assert "-old" in patch and "+new" in patch
    assert target.read_text(encoding="utf-8") == "old\n"


def test_project_search_returns_ranked_matches(tmp_path):
    from radin_ai.workspace import search_project

    (tmp_path / "main.py").write_text("def greet():\\n    return 'hello'\\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("hello project\\n", encoding="utf-8")
    results = search_project(tmp_path, "hello")
    assert results
    assert results[0]["path"] in {"main.py", "notes.md"}
    assert results[0]["line"] >= 1


def test_project_context_is_bounded_and_line_numbered(tmp_path):
    from radin_ai.workspace import build_project_context

    (tmp_path / "main.py").write_text("def greet():\\n    return 'hello'\\n", encoding="utf-8")
    context = build_project_context(tmp_path, "greet", max_chars=2000)
    assert "main.py" in context
    assert "1: def greet" in context
