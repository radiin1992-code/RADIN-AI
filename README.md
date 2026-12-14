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
