"""Supervised instruction fine-tuning with prompt-masked completion loss."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from .dataset import validate_jsonl
from .model import TinyTransformer
from .tokenizer import ByteTokenizer


def encode_example(record: dict, tokenizer: ByteTokenizer, context: int) -> tuple[list[int], list[int]]:
    prefix = f"### User\n{record['prompt']}\n### Assistant\n"
    prefix_ids = tokenizer.encode(prefix)
    completion_ids = tokenizer.encode(record["completion"] + "\n<|end_example|>\n")
    available = context + 1 - len(prefix_ids)
    if available < 1:
        raise ValueError("Prompt is longer than the configured context")
    token_ids = prefix_ids + completion_ids[:available]
    if len(token_ids) <= len(prefix_ids):
        raise ValueError("Completion has no trainable tokens")
    inputs = token_ids[:-1]
    targets = token_ids[1:]
    targets[:len(prefix_ids) - 1] = [-100] * (len(prefix_ids) - 1)
    return inputs, targets


def collate_batch(examples: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    if not examples:
        raise ValueError("Cannot create an empty batch")
    width = max(len(inputs) for inputs, _ in examples)
    inputs_batch, targets_batch = [], []
    for inputs, targets in examples:
        padding = width - len(inputs)
        inputs_batch.append(inputs + [0] * padding)
        targets_batch.append(targets + [-100] * padding)
    return torch.tensor(inputs_batch, dtype=torch.long), torch.tensor(targets_batch, dtype=torch.long)


def train_sft(data_path: str, output_path: str, steps: int = 1000, context: int = 256,
              batch_size: int = 8, learning_rate: float = 1e-4, width: int = 128,
              heads: int = 4, layers: int = 4, seed: int = 42,
              init_checkpoint: str | None = None):
    if steps < 1 or context < 16 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Invalid SFT training settings")
    report = validate_jsonl(data_path)
    if report["errors"]:
        raise ValueError("Dataset rejected: " + "; ".join(report["errors"][:8]))
    records = report["accepted"]
    if len(records) < 2:
        raise ValueError("SFT requires at least two accepted records for train/validation split")

    random.seed(seed)
    torch.manual_seed(seed)
    random.shuffle(records)
    split = max(1, int(len(records) * 0.9))
    split = min(split, len(records) - 1)
    train_records, val_records = records[:split], records[split:]
    tokenizer = ByteTokenizer()
    encoded_train = [encode_example(item, tokenizer, context) for item in train_records]
    encoded_val = [encode_example(item, tokenizer, context) for item in val_records]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyTransformer(vocab_size=256, width=width, heads=heads,
                            layers=layers, context=context, dropout=0.1).to(device)
    if init_checkpoint:
        initial = torch.load(init_checkpoint, map_location=device, weights_only=True)
        if initial.get("config") != model.config:
            raise ValueError("Initial checkpoint model configuration must exactly match SFT settings")
        if initial.get("config", {}).get("vocab_size") != 256:
            raise ValueError("Initial checkpoint must use the 256-token byte tokenizer")
        model.load_state_dict(initial["state_dict"])
        print(f"Initialized from pretrained checkpoint: {init_checkpoint}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    def sample_batch(pool):
        chosen = random.choices(pool, k=batch_size)
        x, y = collate_batch(chosen)
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        results = {}
        for label, pool in (("train", encoded_train), ("validation", encoded_val)):
            values = []
            for _ in range(5):
                x, y = sample_batch(pool)
                logits = model(x)
                values.append(F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
                ).item())
            results[label] = sum(values) / len(values)
        model.train()
        return results

    model.train()
    for step in range(1, steps + 1):
        x, y = sample_batch(encoded_train)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               y.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == steps:
            metrics = estimate_loss()
            print(f"step {step}/{steps} train_loss={metrics['train']:.4f} "
                  f"val_loss={metrics['validation']:.4f}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    corpus_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    initial_hash = hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest() if init_checkpoint else None
    torch.save({"config": model.config, "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "step": steps,
                "task": "instruction_sft", "corpus_sha256": corpus_hash,
                "initial_checkpoint_sha256": initial_hash}, temporary)
    temporary.replace(out)
    tokenizer.save(out.with_suffix(".vocab.json"))
    print(f"Saved SFT checkpoint: {out}")
    print(f"Device: {device}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Provenance-validated JSONL instruction dataset")
    parser.add_argument("--out", default="checkpoints/radin-sft.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init-checkpoint", help="Optional matching pretrained byte-tokenizer checkpoint")
    args = parser.parse_args()
    train_sft(args.data, args.out, args.steps, args.context, args.batch_size,
              args.learning_rate, args.width, args.heads, args.layers, args.seed,
              args.init_checkpoint)


if __name__ == "__main__":
    main()
