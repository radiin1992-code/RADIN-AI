"""Command-line interface for RADIN AI."""

from __future__ import annotations

import argparse
import hashlib
import math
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
    expected_tokenizer_hash = payload.get("tokenizer_sha256")
    if expected_tokenizer_hash:
        actual_tokenizer_hash = hashlib.sha256(vocab_path.read_bytes()).hexdigest()
        if actual_tokenizer_hash != expected_tokenizer_hash:
            raise ValueError("Tokenizer file does not match the checkpoint fingerprint")
    if len(tokenizer.vocabulary) != payload["config"]["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size does not match the checkpoint")
    model = TinyTransformer(**payload["config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, tokenizer


def build_chat_prompt(history: list[tuple[str, str]], user_message: str) -> str:
    turns = "".join(f"### User\n{user}\n### Assistant\n{assistant}\n" for user, assistant in history)
    return turns + f"### User\n{user_message}\n### Assistant\n"


def clean_chat_completion(text: str) -> str:
    for marker in ("\n### User", "\n<|end_example|>", "\n### Assistant"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()


def fit_chat_prompt(history: list[tuple[str, str]], user_message: str, tokenizer,
                    context: int) -> list[int]:
    """Fit a chat prompt without discarding its role markers or current request."""
    if context < 2:
        raise ValueError("context must be at least 2")
    # Work on a copy: fitting a prompt must not silently erase the caller's
    # conversation history. The caller can keep the full history and trim it
    # according to its own retention policy.
    trimmed_history = list(history)
    while trimmed_history:
        candidate = tokenizer.encode(build_chat_prompt(trimmed_history, user_message))
        if len(candidate) < context:
            return candidate
        trimmed_history.pop(0)

    prefix = tokenizer.encode("### User\n")
    suffix = tokenizer.encode("\n### Assistant\n")
    message = tokenizer.encode(user_message)
    available = context - 1 - len(prefix) - len(suffix)
    if available < 0:
        raise ValueError("Model context is too small for the chat prompt template")
    if len(message) > available:
        message = message[-available:] if available else []
    return prefix + message + suffix


def chat(checkpoint: str, max_new_tokens: int = 160, temperature: float = 0.8):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(checkpoint, device)
    history: list[tuple[str, str]] = []
    print("RADIN AI local model. Commands: /clear, /exit")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message == "/exit":
            break
        if message == "/clear":
            history.clear()
            print("RADIN: Conversation context cleared.")
            continue
        if not message:
            continue

        context = model.config["context"]
        ids = fit_chat_prompt(history, message, tokenizer, context)
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        output = model.generate(tokens, max_new_tokens=max_new_tokens,
                                temperature=temperature, top_k=40 if temperature else None)
        answer = clean_chat_completion(tokenizer.decode(output[0].tolist()[len(ids):]))
        print(f"RADIN: {answer}")
        history.append((message, answer))
        # Bound stored history; model context is also clipped on every turn.
        history = history[-12:]


def main():
    parser = argparse.ArgumentParser(prog="radin")
    sub = parser.add_subparsers(dest="command", required=True)

    chat_parser = sub.add_parser("chat", help="Chat with a local trained checkpoint")
    chat_parser.add_argument("--checkpoint", required=True)
    chat_parser.add_argument("--max-new-tokens", type=int, default=160)
    chat_parser.add_argument("--temperature", type=float, default=0.8)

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
        if args.max_new_tokens < 1 or not math.isfinite(args.temperature) or args.temperature < 0:
            parser.error("--max-new-tokens must be positive and --temperature non-negative")
        chat(args.checkpoint, args.max_new_tokens, args.temperature)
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
