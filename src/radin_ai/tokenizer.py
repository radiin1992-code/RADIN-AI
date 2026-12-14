"""Tokenizers used by RADIN AI experiments."""
from __future__ import annotations
import json
import os
import tempfile
from pathlib import Path

class CharTokenizer:
    """Legacy Unicode-character tokenizer."""
    kind = "char"
    def __init__(self, vocabulary: list[str]):
        if not isinstance(vocabulary, list) or not vocabulary or any(not isinstance(token, str) or not token for token in vocabulary):
            raise ValueError("Vocabulary must be a non-empty list of non-empty strings")
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary entries must be unique")
        self.vocabulary = vocabulary
        self.stoi = {token: index for index, token in enumerate(vocabulary)}
        self.unk_id = self.stoi.get("�", 0)
    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Training text cannot be empty")
        vocab = sorted(set(text))
        if "�" not in vocab:
            vocab.insert(0, "�")
        return cls(vocab)
    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(char, self.unk_id) for char in text]
    def decode(self, ids: list[int]) -> str:
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(self.vocabulary) for i in ids):
            raise ValueError("Token ID is outside the character vocabulary")
        return "".join(self.vocabulary[i] for i in ids)
    def save(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), self.vocabulary)

class ByteTokenizer:
    """UTF-8 byte tokenizer with a fixed 256-token vocabulary."""
    kind = "byte"
    vocabulary = list(range(256))
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))
    def decode(self, ids: list[int]) -> str:
        if any(not isinstance(token_id, int) or isinstance(token_id, bool)
               or token_id < 0 or token_id > 255 for token_id in ids):
            raise ValueError("Token ID is outside the byte vocabulary")
        return bytes(ids).decode("utf-8", errors="replace")
    def save(self, path: str | Path) -> None:
        _atomic_write_json(Path(path), {"type": "byte", "vocab_size": 256})

def _atomic_write_json(target: Path, value) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def load_tokenizer(path: str | Path):
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid tokenizer file: {exc}") from exc
    if isinstance(raw, dict) and raw.get("type") == "byte" and raw.get("vocab_size") == 256:
        return ByteTokenizer()
    if isinstance(raw, list):
        return CharTokenizer(raw)
    raise ValueError("Unsupported tokenizer file format")
