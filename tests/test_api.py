from fastapi import HTTPException
import pytest

from radin_ai import api


def test_health_reports_setup_required_without_checkpoint(monkeypatch):
    monkeypatch.setattr(api, "_model", None)
    monkeypatch.setattr(api, "_tokenizer", None)
    monkeypatch.setattr(api, "_model_error", "checkpoint missing")
    result = api.health()
    assert result["status"] == "setup_required"
    assert result["model_loaded"] is False


def test_chat_fails_closed_when_model_is_not_loaded(monkeypatch):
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
