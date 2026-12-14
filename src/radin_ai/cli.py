"""Command-line interface for RADIN AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import TinyTransformer
from .tokenizer import load_tokenizer
from .workspace import apply_file_change, build_project_context, list_project_files, propose_file_change


def load_model(checkpoint: str, device: str):
    path = Path(checkpoint)
    payload = torch.load(path, map_location=device, weights_only=True)
    vocab_path = path.with_suffix(".vocab.json")
    tokenizer = load_tokenizer(vocab_path)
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

    project = sub.add_parser("project", help="Inspect a local source-code project")
    project_sub = project.add_subparsers(dest="project_command", required=True)
    files_parser = project_sub.add_parser("files", help="List supported project text files")
    files_parser.add_argument("--root", default=".")
    files_parser.add_argument("--limit", type=int, default=300)
    context_parser = project_sub.add_parser("context", help="Retrieve relevant project context")
    context_parser.add_argument("--root", default=".")
    context_parser.add_argument("--query", required=True)
    context_parser.add_argument("--max-files", type=int, default=8)
    context_parser.add_argument("--max-chars", type=int, default=24000)
    diff_parser = project_sub.add_parser("diff", help="Create a review-only diff from a replacement text file")
    diff_parser.add_argument("--root", default=".")
    diff_parser.add_argument("--path", required=True, help="Existing project-relative file")
    diff_parser.add_argument("--replacement", required=True, help="Path to replacement UTF-8 text")
    review_parser = project_sub.add_parser("review", help="Run a read-only Python security review")
    review_parser.add_argument("--root", default=".")
    review_parser.add_argument("--limit", type=int, default=300)
    apply_parser = project_sub.add_parser("apply", help="Apply a reviewed replacement with explicit confirmation")
    apply_parser.add_argument("--root", default=".")
    apply_parser.add_argument("--path", required=True)
    apply_parser.add_argument("--replacement", required=True)
    apply_parser.add_argument("--expected-sha256", required=True, help="SHA-256 of the file version reviewed")
    apply_parser.add_argument("--confirm", action="store_true", help="Confirm this exact file replacement")

    args = parser.parse_args()
    if args.command == "chat":
        chat(args.checkpoint)
    elif args.command == "project" and args.project_command == "files":
        for path in list_project_files(args.root, limit=args.limit):
            print(path)
    elif args.command == "project" and args.project_command == "context":
        print(build_project_context(args.root, args.query, args.max_files, args.max_chars))
    elif args.command == "project" and args.project_command == "diff":
        replacement = Path(args.replacement).read_text(encoding="utf-8")
        patch = propose_file_change(args.root, args.path, replacement)
        print(patch, end="")
    elif args.command == "project" and args.project_command == "review":
        import json
        from .review import review_project
        findings = review_project(args.root, args.limit)
        print(json.dumps({"finding_count": len(findings), "findings": findings}, indent=2))
        if any(item["severity"] in {"high", "error"} for item in findings):
            raise SystemExit(1)
    elif args.command == "project" and args.project_command == "apply":
        replacement = Path(args.replacement).read_text(encoding="utf-8")
        result = apply_file_change(args.root, args.path, replacement,
                                   args.expected_sha256, confirmed=args.confirm)
        print(f"Applied: {result['path']}")
        print(f"Backup: {result['backup']}")
        print(f"New SHA-256: {result['new_sha256']}")


if __name__ == "__main__":
    main()
