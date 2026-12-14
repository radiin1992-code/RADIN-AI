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
        raise ValueError(f"Evaluation corpus must contain more than {context} known characters")
    data = torch.tensor(ids, dtype=torch.long)
    losses = []
    model.eval()
    for start in range(0, len(data) - context, batch_size):
        windows = [data[i:i + context + 1] for i in range(start, min(start + batch_size, len(data) - context))]
        if not windows:
            continue
        batch = torch.stack(windows).to(device)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1), reduction="sum")
        losses.append((loss.item(), batch[:, 1:].numel()))
    total_loss = sum(item[0] for item in losses)
    total_tokens = sum(item[1] for item in losses)
    mean_loss = total_loss / total_tokens
    return {"loss": mean_loss, "perplexity": math.exp(min(mean_loss, 80.0)), "tokens": float(total_tokens)}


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
