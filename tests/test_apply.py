import hashlib
import pytest

from radin_ai.workspace import apply_file_change


def test_apply_requires_explicit_confirmation(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(PermissionError):
        apply_file_change(tmp_path, "app.py", "value = 2\n", digest)


def test_apply_rejects_stale_review_hash(tmp_path):
    target = tmp_path / "app.py"
    target.write_text("value = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed since review"):
        apply_file_change(tmp_path, "app.py", "value = 2\n", "0" * 64, confirmed=True)
    assert target.read_text(encoding="utf-8") == "value = 1\n"


def test_apply_creates_backup_and_replaces_atomically(tmp_path):
    target = tmp_path / "app.py"
    original = "value = 1\n"
    target.write_text(original, encoding="utf-8")
    digest = hashlib.sha256(original.encode()).hexdigest()
    result = apply_file_change(tmp_path, "app.py", "value = 2\n", digest, confirmed=True)
    assert target.read_text(encoding="utf-8") == "value = 2\n"
    assert (tmp_path / result["backup"]).read_text(encoding="utf-8") == original
    assert result["previous_sha256"] == digest
