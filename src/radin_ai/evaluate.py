"""Evaluate a trained RADIN AI checkpoint on a UTF-8 text corpus."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .cli import load_model


@torch.no_grad()
def evaluate(checkpoint: str, text_path: str, batch_size: int = 16) -> dict[str, float]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(checkpoint, device)
    text = Path(text_path).read_text(encoding="utf-8")
    ids = tokenizer.encode(text)
    context = model.config["context"]
    if len(ids) <= context:
        raise ValueError(f"Evaluation corpus must contain more than {context} tokens")
    data = torch.tensor(ids, dtype=torch.long)

    # Non-overlapping windows ensure every next-token target is counted exactly once.
    buckets: dict[int, list[torch.Tensor]] = {}
    for start in range(0, len(data) - 1, context):
        window = data[start:start + context + 1]
        if window.numel() >= 2:
            buckets.setdefault(window.numel(), []).append(window)

    total_loss = 0.0
    total_tokens = 0
    model.eval()
    for windows in buckets.values():
        for offset in range(0, len(windows), batch_size):
            batch = torch.stack(windows[offset:offset + batch_size]).to(device)
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                batch[:, 1:].reshape(-1),
                reduction="sum",
            )
            total_loss += loss.item()
            total_tokens += batch[:, 1:].numel()

    mean_loss = total_loss / total_tokens
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "tokens": float(total_tokens),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    metrics = evaluate(args.checkpoint, args.text, args.batch_size)
    print(f"loss: {metrics['loss']:.4f}")
    print(f"perplexity: {metrics['perplexity']:.3f}")
    print(f"tokens: {int(metrics['tokens'])}")


if __name__ == "__main__":
    main()
