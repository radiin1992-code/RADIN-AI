"""Train the tiny Transformer from a plain-text corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import TinyTransformer
from .tokenizer import CharTokenizer


def train(text_path: str, output_path: str, steps: int = 300,
          context: int = 128, batch_size: int = 32, learning_rate: float = 3e-4):
    text = Path(text_path).read_text(encoding="utf-8")
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(data) < context + 2:
        raise ValueError(f"Corpus must contain at least {context + 2} characters")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyTransformer(len(tokenizer.vocabulary), context=context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    def batch():
        starts = torch.randint(0, len(data) - context - 1, (batch_size,))
        x = torch.stack([data[i:i + context] for i in starts]).to(device)
        y = torch.stack([data[i + 1:i + context + 1] for i in starts]).to(device)
        return x, y

    model.train()
    for step in range(1, steps + 1):
        x, y = batch()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"step {step}/{steps} loss={loss.item():.4f}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, out)
    tokenizer.save(out.with_suffix(".vocab.json"))
    print(f"Saved checkpoint: {out}")
    print(f"Saved vocabulary: {out.with_suffix('.vocab.json')}")
    print(f"Device: {device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="UTF-8 training text")
    parser.add_argument("--out", default="checkpoints/radin-tiny.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--context", type=int, default=128)
    args = parser.parse_args()
    train(args.text, args.out, args.steps, args.context)


if __name__ == "__main__":
    main()
