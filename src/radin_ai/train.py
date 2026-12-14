"""Train and resume the tiny Transformer from a UTF-8 text corpus."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import TinyTransformer
from .tokenizer import ByteTokenizer, CharTokenizer, load_tokenizer


def corpus_fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def train(text_path: str, output_path: str, steps: int = 300, context: int = 128,
          batch_size: int = 32, learning_rate: float = 3e-4, width: int = 128,
          heads: int = 4, layers: int = 4, dropout: float = 0.1, seed: int = 42,
          eval_interval: int = 50, resume: bool = False, tokenizer_kind: str = "byte"):
    if (steps < 1 or context < 2 or batch_size < 1 or
            not math.isfinite(learning_rate) or learning_rate <= 0 or eval_interval < 1 or
            not math.isfinite(dropout) or not 0 <= dropout < 1):
        raise ValueError("Invalid training settings")
    out = Path(output_path)
    if resume and not out.is_file():
        raise FileNotFoundError("Cannot resume: checkpoint does not exist")
    if not resume and out.exists():
        raise FileExistsError("Checkpoint already exists; choose a new path or use --resume")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    text = Path(text_path).read_text(encoding="utf-8")
    if tokenizer_kind not in ("byte", "char"):
        raise ValueError("tokenizer_kind must be byte or char")
    tokenizer = ByteTokenizer() if tokenizer_kind == "byte" else CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    if len(data) < context * 2 + 2:
        raise ValueError(f"Encoded corpus must contain at least {context * 2 + 2} tokens")

    split = max(context + 1, int(len(data) * 0.9))
    split = min(split, len(data) - context - 1)
    train_data, val_data = data[:split], data[split:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.parent.mkdir(parents=True, exist_ok=True)
    vocab_path = out.with_suffix(".vocab.json")
    config = {"vocab_size": len(tokenizer.vocabulary), "width": width, "heads": heads,
              "layers": layers, "context": context, "dropout": dropout}
    model = TinyTransformer(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start_step = 0

    if resume:
        if not vocab_path.exists():
            raise FileNotFoundError("Cannot resume: checkpoint or vocabulary is missing")
        saved = torch.load(out, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Resume configuration differs from saved checkpoint")
        if saved.get("corpus_sha256") != corpus_fingerprint(text):
            raise ValueError("Training corpus changed; resume requires the exact original corpus")
        expected_tokenizer_hash = saved.get("tokenizer_sha256")
        if expected_tokenizer_hash and hashlib.sha256(vocab_path.read_bytes()).hexdigest() != expected_tokenizer_hash:
            raise ValueError("Tokenizer file does not match the saved checkpoint")
        model.load_state_dict(saved["state_dict"])
        if "optimizer_state" in saved:
            optimizer.load_state_dict(saved["optimizer_state"])
        start_step = int(saved.get("step", 0))
        tokenizer = load_tokenizer(vocab_path)
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng_states"]])
        if tokenizer.kind != tokenizer_kind:
            raise ValueError("Tokenizer type differs from saved checkpoint")
        if tokenizer_kind == "char" and tokenizer.vocabulary != CharTokenizer.from_text(text).vocabulary:
            raise ValueError("Corpus vocabulary changed; resume with the original corpus")

    def get_batch(source: torch.Tensor):
        starts = torch.randint(0, len(source) - context, (batch_size,))
        x = torch.stack([source[i:i + context] for i in starts]).to(device)
        y = torch.stack([source[i + 1:i + context + 1] for i in starts]).to(device)
        return x, y

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        values = {}
        for label, source in (("train", train_data), ("validation", val_data)):
            samples = []
            for _ in range(5):
                x, y = get_batch(source)
                logits = model(x)
                samples.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item())
            values[label] = sum(samples) / len(samples)
        model.train()
        return values

    model.train()
    final_step = start_step + steps
    for step in range(start_step + 1, final_step + 1):
        x, y = get_batch(train_data)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == start_step + 1 or step % eval_interval == 0 or step == final_step:
            metrics = estimate_loss()
            print(f"step {step}/{final_step} train_loss={metrics['train']:.4f} "
                  f"val_loss={metrics['validation']:.4f}")

    tokenizer.save(vocab_path)
    tokenizer_hash = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{out.name}.", suffix=".tmp", dir=out.parent
    )
    os.close(descriptor)
    temporary_checkpoint = Path(temporary_name)
    try:
        torch.save({"config": model.config, "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "step": final_step, "seed": seed,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "corpus_sha256": corpus_fingerprint(text),
                    "tokenizer_sha256": tokenizer_hash}, temporary_checkpoint)
        os.replace(temporary_checkpoint, out)
    finally:
        temporary_checkpoint.unlink(missing_ok=True)
    print(f"Saved checkpoint: {out}")
    print(f"Saved vocabulary: {vocab_path}")
    print(f"Device: {device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="UTF-8 training text")
    parser.add_argument("--out", default="checkpoints/radin-tiny.pt")
    parser.add_argument("--steps", type=int, default=300, help="Additional training steps")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tokenizer", choices=["byte", "char"], default="byte")
    args = parser.parse_args()
    train(args.text, args.out, args.steps, args.context, args.batch_size,
          args.learning_rate, args.width, args.heads, args.layers, args.dropout,
          args.seed, args.eval_interval, args.resume, args.tokenizer)


if __name__ == "__main__":
    main()
