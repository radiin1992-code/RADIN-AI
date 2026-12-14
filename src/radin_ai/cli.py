"""Command-line interface for RADIN AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import TinyTransformer
from .tokenizer import CharTokenizer


def load_model(checkpoint: str, device: str):
    path = Path(checkpoint)
    payload = torch.load(path, map_location=device, weights_only=True)
    vocab_path = path.with_suffix(".vocab.json")
    tokenizer = CharTokenizer.load(vocab_path)
    model = TinyTransformer(**payload["config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, tokenizer


def chat(checkpoint: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(checkpoint, device)
    print("RADIN AI local model. Type /exit to quit.")
    while True:
        try:
            prompt = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip() == "/exit":
            break
        ids = tokenizer.encode(prompt)
        if not ids:
            print("RADIN: Please enter some text.")
            continue
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.generate(tokens, max_new_tokens=160)
        answer = tokenizer.decode(output[0].tolist()[len(ids):])
        print(f"RADIN: {answer}")


def main():
    parser = argparse.ArgumentParser(prog="radin")
    sub = parser.add_subparsers(dest="command", required=True)
    chat_parser = sub.add_parser("chat", help="Chat with a local trained checkpoint")
    chat_parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    if args.command == "chat":
        chat(args.checkpoint)


if __name__ == "__main__":
    main()
