"""Small decoder-only Transformer for educational from-scratch experiments."""

from __future__ import annotations

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, context: int, dropout: float):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError("width must be positive and divisible by heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.tril(torch.ones(context, context, dtype=torch.bool)), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        if length > self.mask.size(0):
            raise ValueError("Input exceeds attention context")
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, length, self.heads, self.head_width)
        q, k, v = (part.view(shape).transpose(1, 2) for part in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / (self.head_width ** 0.5)
        scores = scores.masked_fill(~self.mask[:length, :length], float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, context: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = CausalSelfAttention(width, heads, context, dropout)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(),
                                 nn.Linear(width * 4, width), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size: int, width: int = 128, heads: int = 4,
                 layers: int = 4, context: int = 256, dropout: float = 0.1):
        super().__init__()
        if vocab_size < 2 or width < 1 or heads < 1 or layers < 1 or context < 2:
            raise ValueError("Invalid model dimensions")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("dropout must be finite and in the range [0, 1)")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.config = {"vocab_size": vocab_size, "width": width, "heads": heads,
                       "layers": layers, "context": context, "dropout": dropout}
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*[Block(width, heads, context, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def _validate_tokens(self, tokens: torch.Tensor) -> None:
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence]")
        if tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("tokens must use an integer dtype")
        if tokens.numel() and (tokens.min().item() < 0 or
                               tokens.max().item() >= self.config["vocab_size"]):
            raise ValueError("token ID is outside the model vocabulary")

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        self._validate_tokens(tokens)
        _, length = tokens.shape
        if length == 0 or length > self.config["context"]:
            raise ValueError("Input length must be within configured context")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        return self.output(self.norm(self.blocks(x)))

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, max_new_tokens: int = 100,
                 temperature: float = 0.8, top_k: int | None = 40) -> torch.Tensor:
        self._validate_tokens(tokens)
        if tokens.size(1) == 0:
            raise ValueError("generation prompt must be a non-empty 2D tensor")
        if (not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool)
                or max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0):
            raise ValueError("max_new_tokens must be a non-negative integer and temperature finite and non-negative")
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                logits = self(tokens[:, -self.config["context"]:])[:, -1, :]
                if temperature == 0:
                    next_token = logits.argmax(dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None and 0 < top_k < logits.size(-1):
                        cutoff = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
                        logits = logits.masked_fill(logits < cutoff, float("-inf"))
                    next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                tokens = torch.cat((tokens, next_token), dim=1)
        finally:
            self.train(was_training)
        return tokens
