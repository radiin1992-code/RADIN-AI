"""Tokenizers used by RADIN AI experiments."""
from __future__ import annotations
import json
from pathlib import Path

class CharTokenizer:
    """Legacy Unicode-character tokenizer."""
    kind = "char"
    def __init__(self, vocabulary: list[str]):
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
        return "".join(self.vocabulary[i] for i in ids if 0 <= i < len(self.vocabulary))
    def save(self, path: str | Path) -> None:
        target = Path(path)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps(self.vocabulary, ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)

class ByteTokenizer:
    """UTF-8 byte tokenizer with a fixed 256-token vocabulary."""
    kind = "byte"
    vocabulary = list(range(256))
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))
    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if 0 <= i <= 255).decode("utf-8", errors="replace")
    def save(self, path: str | Path) -> None:
        target = Path(path)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(json.dumps({"type": "byte", "vocab_size": 256}), encoding="utf-8")
        temporary.replace(target)

def load_tokenizer(path: str | Path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("type") == "byte":
        return ByteTokenizer()
    if isinstance(raw, list):
        return CharTokenizer(raw)
    raise ValueError("Unsupported tokenizer file format")
