from fastapi import HTTPException
import pytest

from radin_ai import api


def test_health_reports_setup_required_without_checkpoint(monkeypatch):
    monkeypatch.setattr(api, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_tokenizer", None)
    monkeypatch.setattr(api, "_model_error", "checkpoint missing")
    result = api.health()
    assert result["status"] == "setup_required"
    assert result["model_loaded"] is False


def test_chat_fails_closed_when_model_is_not_loaded(monkeypatch):
    monkeypatch.setattr(api, "_ensure_loaded", lambda: None)
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_tokenizer", None)
    monkeypatch.setattr(api, "_model_error", "checkpoint missing")
    request = api.ChatRequest(message="Hello")
    with pytest.raises(HTTPException) as error:
        api.chat(request)
    assert error.value.status_code == 503
    assert "checkpoint missing" in error.value.detail


def test_chat_request_limits_are_validated():
    with pytest.raises(ValueError):
        api.ChatRequest(message="")
    with pytest.raises(ValueError):
        api.ChatRequest(message="hello", max_new_tokens=9999)



def test_release_asset_url_is_pinned_to_official_repository(monkeypatch):
    assert api._release_asset_url("radin.pt").endswith("/radin.pt")
    monkeypatch.setenv("RADIN_MODEL_RELEASE_BASE", "https://example.com/model")
    with pytest.raises(ValueError, match="official RADIN"):
        api._release_asset_url("radin.pt")


def test_release_asset_url_rejects_unknown_asset():
    with pytest.raises(ValueError, match="Unsupported"):
        api._release_asset_url("untrusted.bin")



def test_release_checkpoint_download_verifies_hashes(monkeypatch, tmp_path):
    import hashlib
    import json

    checkpoint_bytes = b"experimental checkpoint"
    vocab_bytes = b'{"type":"byte","vocab_size":256}'
    manifest = {
        "radin.pt": {"sha256": hashlib.sha256(checkpoint_bytes).hexdigest()},
        "radin.vocab.json": {"sha256": hashlib.sha256(vocab_bytes).hexdigest()},
    }
    assets = {
        "SHA256SUMS.json": json.dumps(manifest).encode("utf-8"),
        "radin.pt": checkpoint_bytes,
        "radin.vocab.json": vocab_bytes,
    }
    monkeypatch.setattr(api, "_read_release_asset", lambda name, limit: assets[name])
    checkpoint = tmp_path / "radin.pt"
    api._download_release_checkpoint(checkpoint)
    assert checkpoint.read_bytes() == checkpoint_bytes
    assert checkpoint.with_suffix(".vocab.json").read_bytes() == vocab_bytes


def test_release_checkpoint_download_rejects_hash_mismatch(monkeypatch, tmp_path):
    import json

    assets = {
        "SHA256SUMS.json": json.dumps({
            "radin.pt": {"sha256": "0" * 64},
            "radin.vocab.json": {"sha256": "1" * 64},
        }).encode("utf-8"),
        "radin.pt": b"tampered",
        "radin.vocab.json": b"vocab",
    }
    monkeypatch.setattr(api, "_read_release_asset", lambda name, limit: assets[name])
    checkpoint = tmp_path / "radin.pt"
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        api._download_release_checkpoint(checkpoint)
    assert not checkpoint.exists()



def test_model_bootstrap_retries_after_cooldown(monkeypatch):
    attempts = []
    clock = [100.0]
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_tokenizer", None)
    monkeypatch.setattr(api, "_last_load_attempt", 0.0)
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(api, "_load", lambda: attempts.append(clock[0]))

    api._ensure_loaded()
    api._ensure_loaded()
    assert attempts == [100.0]

    clock[0] = 131.0
    api._ensure_loaded()
    assert attempts == [100.0, 131.0]
