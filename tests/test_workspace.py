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

    (tmp_path / "main.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("hello project\n", encoding="utf-8")
    results = search_project(tmp_path, "hello")
    assert results
    assert results[0]["path"] in {"main.py", "notes.md"}
    assert results[0]["line"] >= 1


def test_project_context_is_bounded_and_line_numbered(tmp_path):
    from radin_ai.workspace import build_project_context

    (tmp_path / "main.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    context = build_project_context(tmp_path, "greet", max_chars=2000)
    assert "main.py" in context
    assert "1: def greet" in context


def test_propose_file_change_only_returns_diff(tmp_path: Path):
    from radin_ai.workspace import propose_file_change

    target = tmp_path / "module.py"
    target.write_text("value = 1\n", encoding="utf-8")
    patch = propose_file_change(tmp_path, "module.py", "value = 2\n")
    assert "-value = 1" in patch
    assert "+value = 2" in patch
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_propose_file_change_rejects_binary_text(tmp_path: Path):
    from radin_ai.workspace import propose_file_change

    (tmp_path / "module.py").write_text("value = 1", encoding="utf-8")
    with pytest.raises(ValueError):
        propose_file_change(tmp_path, "module.py", "bad\x00content")


def test_workspace_blocks_symlinks_outside_project(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("private = True", encoding="utf-8")
    link = project / "linked.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    assert "linked.py" not in list_project_files(project)
    with pytest.raises(ValueError):
        read_project_file(project, "linked.py")


def test_workspace_rejects_invalid_limits(tmp_path: Path):
    with pytest.raises(ValueError):
        list_project_files(tmp_path, limit=0)
    with pytest.raises(ValueError):
        read_project_file(tmp_path, "x.py", max_bytes=-1)


def test_workspace_blocks_direct_secret_file_reads(tmp_path: Path):
    secret = tmp_path / ".env.production.json"
    secret.write_text('{"TOKEN":"do-not-read"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Sensitive"):
        read_project_file(tmp_path, ".env.production.json")


def test_workspace_blocks_symlink_patch_targets(tmp_path: Path):
    from radin_ai.workspace import apply_file_change
    import hashlib

    outside = tmp_path.parent / "outside_target.py"
    outside.write_text("safe = True\n", encoding="utf-8")
    link = tmp_path / "linked.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    digest = hashlib.sha256(outside.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Symbolic-link"):
        apply_file_change(tmp_path, "linked.py", "safe = False\n", digest, confirmed=True)
    assert outside.read_text(encoding="utf-8") == "safe = True\n"



def test_workspace_blocks_symlink_alias_to_sensitive_file(tmp_path: Path):
    from radin_ai.workspace import read_project_file

    secret = tmp_path / "credentials.json"
    secret.write_text('{"api_key":"private"}', encoding="utf-8")
    alias = tmp_path / "notes.txt"
    try:
        alias.symlink_to(secret)
    except OSError:
        pytest.skip("symlinks are unavailable")
    assert "notes.txt" not in list_project_files(tmp_path)
    with pytest.raises(ValueError, match="Symbolic-link|Sensitive"):
        read_project_file(tmp_path, "notes.txt")


def test_workspace_blocks_intermediate_symlink_directory(tmp_path: Path):
    from radin_ai.workspace import read_project_file

    real = tmp_path / "real"
    real.mkdir()
    (real / "module.py").write_text("private = True", encoding="utf-8")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError, match="Symbolic-link"):
        read_project_file(tmp_path, "alias/module.py")
