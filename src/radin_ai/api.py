"""HTTP API for a hosted RADIN AI checkpoint.

Set RADIN_CHECKPOINT to a trained checkpoint path before accepting chat requests.
This API deliberately fails closed when no compatible checkpoint is available.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .cli import clean_chat_completion, fit_chat_prompt, load_model

logger = logging.getLogger("radin_ai.api")

app = FastAPI(title="RADIN AI API", version="0.2.0")
origins = [item.strip() for item in os.getenv("RADIN_ALLOWED_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

_model: Any = None
_tokenizer: Any = None
_model_error: str | None = None
_lock = threading.Lock()
_load_lock = threading.Lock()
_last_load_attempt = 0.0
_LOAD_RETRY_SECONDS = 30.0

_RELEASE_BASE = "https://github.com/radiin1992-code/RADIN-AI/releases/download/radin-experimental"
_MAX_CHECKPOINT_BYTES = 50 * 1024 * 1024
_MAX_VOCAB_BYTES = 1024 * 1024


def _release_asset_url(name: str) -> str:
    base = os.getenv("RADIN_MODEL_RELEASE_BASE", _RELEASE_BASE).rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if (parsed.scheme != "https" or parsed.hostname != "github.com"
            or parsed.path != "/radiin1992-code/RADIN-AI/releases/download/radin-experimental"):
        raise ValueError("RADIN_MODEL_RELEASE_BASE must point to the official RADIN experimental GitHub release")
    if name not in {"SHA256SUMS.json", "radin.pt", "radin.vocab.json"}:
        raise ValueError("Unsupported release asset")
    return f"{base}/{name}"


def _read_release_asset(name: str, limit: int) -> bytes:
    request = urllib.request.Request(
        _release_asset_url(name),
        headers={"User-Agent": "RADIN-AI-model-loader/1.0", "Accept": "application/octet-stream"},
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Release asset exceeds the {limit}-byte safety limit")
    return data


def _download_release_checkpoint(checkpoint: Path) -> None:
    """Fetch only official, checksum-verified model assets from the pinned RADIN release."""
    manifest_bytes = _read_release_asset("SHA256SUMS.json", 64 * 1024)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    checkpoint_name = checkpoint.name
    vocab_path = checkpoint.with_suffix(".vocab.json")
    expected_names = {checkpoint_name, vocab_path.name}
    for name in expected_names:
        entry = manifest.get(name)
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
            raise ValueError(f"Release manifest is missing a SHA-256 entry for {name}")
        expected = entry["sha256"]
        if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected.lower()):
            raise ValueError(f"Release manifest has an invalid SHA-256 for {name}")

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for name, target, limit in (
        (checkpoint_name, checkpoint, _MAX_CHECKPOINT_BYTES),
        (vocab_path.name, vocab_path, _MAX_VOCAB_BYTES),
    ):
        data = _read_release_asset(name, limit)
        actual = hashlib.sha256(data).hexdigest()
        if actual != manifest[name]["sha256"].lower():
            raise ValueError(f"SHA-256 verification failed for release asset {name}")
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_name, target)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


class Turn(BaseModel):
    user: str = Field(min_length=1, max_length=4000)
    assistant: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    max_new_tokens: int = Field(default=160, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=1.5)


class ChatResponse(BaseModel):
    reply: str
    model: str
    local_checkpoint: bool


def _load() -> None:
    global _model, _tokenizer, _model_error
    checkpoint = os.getenv("RADIN_CHECKPOINT", "").strip()
    if not checkpoint:
        _model_error = "RADIN_CHECKPOINT is not configured; upload a trained checkpoint."
        return
    checkpoint_path = Path(checkpoint)
    try:
        vocab_path = checkpoint_path.with_suffix(".vocab.json")
        if not checkpoint_path.is_file() or not vocab_path.is_file():
            logger.info("RADIN checkpoint files missing; downloading pinned, checksum-verified release.")
            _download_release_checkpoint(checkpoint_path)
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _model, _tokenizer = load_model(checkpoint, device)
        _model_error = None
        logger.info("RADIN experimental checkpoint loaded successfully on %s.", device)
    except Exception as exc:
        _model_error = f"Checkpoint setup failed: {type(exc).__name__}: {exc}"
        logger.exception("RADIN model initialization failed: %s", _model_error)


def _ensure_loaded() -> None:
    """Retry a missing release download periodically without blocking every health poll."""
    global _last_load_attempt
    if _model is not None and _tokenizer is not None:
        return
    now = time.monotonic()
    if now - _last_load_attempt < _LOAD_RETRY_SECONDS:
        return
    with _load_lock:
        if _model is not None and _tokenizer is not None:
            return
        now = time.monotonic()
        if now - _last_load_attempt < _LOAD_RETRY_SECONDS:
            return
        _last_load_attempt = now
        _load()


@app.on_event("startup")
def startup() -> None:
    _ensure_loaded()


@app.get("/")
def root() -> dict[str, str]:
    return {"name": "RADIN AI", "status": "online", "docs": "/docs"}


@app.get("/health")
def health() -> dict[str, str | bool]:
    _ensure_loaded()
    return {
        "status": "ready" if _model is not None else "setup_required",
        "model_loaded": _model is not None,
        "message": "Model ready." if _model is not None else (_model_error or "Model unavailable."),
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    _ensure_loaded()
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail=_model_error or "Model is not ready.")
    import torch

    with _lock, torch.inference_mode():
        history = [(turn.user, turn.assistant) for turn in request.history]
        ids = fit_chat_prompt(history, request.message, _tokenizer, _model.config["context"])
        device = next(_model.parameters()).device
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        output = _model.generate(
            tokens,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=40 if request.temperature > 0 else None,
        )
        generated = output[0].tolist()[len(ids):]
        reply = clean_chat_completion(_tokenizer.decode(generated))
    return ChatResponse(reply=reply, model="RADIN-Transformer", local_checkpoint=True)
