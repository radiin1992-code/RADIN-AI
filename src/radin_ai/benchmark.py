"""Run a small, transparent exact-match generation benchmark from JSONL."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import torch

from .cli import load_model


def normalize_answer(value: str) -> str:
    return " ".join(value.strip().split()).casefold()


@torch.no_grad()
def run_benchmark(checkpoint: str, dataset_path: str, max_new_tokens: int = 128,
                  temperature: float = 0.0, report_path: str | None = None) -> dict:
    if (not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1 or not math.isfinite(temperature) or temperature < 0):
        raise ValueError("max_new_tokens must be a positive integer and temperature finite and non-negative")
    records = []
    for line_no, line in enumerate(Path(dataset_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("prompt"), str) or not isinstance(row.get("reference"), str):
            raise ValueError(f"Line {line_no} must contain string prompt and reference fields")
        records.append(row)
    if not records:
        raise ValueError("Benchmark dataset is empty")

    target = None
    if report_path:
        target = Path(report_path)
        protected_inputs = {Path(checkpoint).resolve(), Path(dataset_path).resolve()}
        if target.resolve() in protected_inputs:
            raise ValueError("Benchmark report must not overwrite its checkpoint or dataset")
        if target.exists():
            raise FileExistsError(f"Benchmark report already exists: {target}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(checkpoint, device)
    results = []
    for index, row in enumerate(records, 1):
        prompt_ids = tokenizer.encode(row["prompt"])
        if not prompt_ids:
            raise ValueError(f"Line {index} has an empty tokenized prompt")
        prompt = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output = model.generate(prompt, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_k=40 if temperature else None)
        generated = tokenizer.decode(output[0].tolist()[len(prompt_ids):])
        expected = row["reference"]
        results.append({
            "id": row.get("id", str(index)),
            "exact_match": normalize_answer(generated) == normalize_answer(expected),
            "generated": generated,
            "reference": expected,
        })
    score = sum(item["exact_match"] for item in results) / len(results)
    report = {
        "checkpoint": str(checkpoint),
        "dataset": str(dataset_path),
        "examples": len(results),
        "exact_match_accuracy": score,
        "metric_note": "Exact string match is strict and does not measure semantic correctness or general coding ability.",
        "results": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            temporary.write_text(rendered + "\n", encoding="utf-8")
            os.link(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="JSONL records with prompt and reference")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--report")
    args = parser.parse_args()
    run_benchmark(args.checkpoint, args.data, args.max_new_tokens,
                  args.temperature, args.report)


if __name__ == "__main__":
    main()
