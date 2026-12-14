# RADIN AI

An independent, local-first AI coding assistant research project. No hosted model API is used.

**Honest status:** this is an early research foundation, not a Claude-level model. A tiny Transformer trained on a tiny sample corpus will not have useful general coding ability. Matching frontier coding assistants requires enormous high-quality licensed datasets, substantial compute, careful post-training, and rigorous evaluations.

## What exists
- A decoder-only Transformer implemented directly in PyTorch.
- Character tokenizer and reproducible training script.
- Local checkpoint loading and interactive CLI.
- Tests for model shape, generation, and tokenization.

## Quick start (Python 3.10+)
```bash
python -m venv .venv
# activate the environment, then:
pip install -e ".[dev]"
python -m radin_ai.train --text data/sample_corpus.txt --out checkpoints/tiny.pt --steps 300
radin chat --checkpoint checkpoints/tiny.pt
pytest
```

The sample corpus only smoke-tests the pipeline. Replace it with a large, diverse dataset whose license permits training before expecting meaningful language ability. Never scrape private data or assume public text is automatically licensed for model training.

## Roadmap
1. [x] Tiny decoder-only Transformer, tokenizer, training, local inference.
2. [ ] Subword tokenizer, data provenance manifests, resumable training.
3. [ ] Curated coding corpus with documented licenses.
4. [ ] Unit-test, code-generation, and repair benchmarks with published results.
5. [ ] Safe coding workspace: inspect files, propose diffs, request approval, run tests in isolation.
6. [ ] Efficient quantized inference and Android-friendly client.

## Safety
Generated code is untrusted. RADIN must never silently run shell commands, install dependencies, access secrets, or overwrite files. Any execution should happen in an isolated sandbox after explicit user approval.

## License
Original source code: MIT. Model weights and training datasets require separate provenance and license records.


## Training controls

The trainer defaults to a UTF-8 byte tokenizer, which can represent source code and multilingual text without unknown characters. The legacy character tokenizer remains available.

```bash
python -m radin_ai.train --text data/sample_corpus.txt --out checkpoints/radin.pt --steps 500 --tokenizer byte
```

Training reports training and validation loss. Continue an existing checkpoint with the same corpus and model settings by adding `--resume`.

```bash
python -m radin_ai.train --text data/sample_corpus.txt --out checkpoints/radin.pt --steps 500 --tokenizer byte --resume
radin-eval --checkpoint checkpoints/radin.pt --text data/evaluation.txt
```

Perplexity is a language-model diagnostic, not a coding-quality score. The tiny example corpus only checks the pipeline; useful coding ability requires a large, diverse, legally usable dataset and careful benchmarks.


## Curated training data

Training examples should be JSONL records with non-empty `prompt`, `completion`, `source`, and `license` fields. RADIN AI rejects unknown licenses, duplicate pairs, malformed rows, and several common exposed-secret patterns. Review each source and its license before including it; the built-in allowlist is a conservative project policy, not legal advice.

```bash
radin-data data/curated.jsonl
radin-data data/curated.jsonl --build data/curated-corpus.txt
python -m radin_ai.train --text data/curated-corpus.txt --out checkpoints/coding.pt --steps 1000
```

The corpus builder refuses to proceed if any row is rejected and writes a companion provenance manifest containing each source, license, and content hash. Never place private code, credentials, personal data, or material without a clear right to use it in a training dataset.


## Local project inspection

The CLI can inventory supported source files and retrieve bounded, line-numbered context relevant to a task. These commands are read-only:

```bash
radin project files --root /path/to/project
radin project context --root /path/to/project --query "authentication login session"
```

This is the project-context layer for a future coding agent. It does not execute project commands or apply generated patches.
