"""A deliberately simple character tokenizer for the first tiny model."""

from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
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
        Path(path).write_text(json.dumps(self.vocabulary, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        vocab = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab)
