# RADIN AI — Model Card

## Model identity

- Project: RADIN AI
- Architecture: decoder-only Transformer implemented in PyTorch
- Tokenization: UTF-8 byte tokenizer (256 tokens) for the current supported SFT path
- Training: local next-token pretraining and supervised instruction fine-tuning
- Inference: local checkpoint loading; no hosted inference API is called
- Status: experimental research prototype

## Intended use

The current implementation is intended for:
- learning how a language model is trained and evaluated;
- testing reproducible local training pipelines;
- experimenting with small, original instruction datasets;
- studying safe project inspection and review workflows.

It is not currently suitable for production coding assistance, security decisions, or unsupervised changes to important software.

## Training data

The repository includes a tiny original smoke-test corpus and 33 original instruction examples in data/curated.jsonl. Their source is identified as 'Original RADIN AI authored training example' and the declared license field is MIT. These examples verify that the pipeline runs; they are not enough to teach general programming. No third-party code corpus is silently downloaded. Future additions must have verifiable source, license/terms, deduplication, and secret scanning before inclusion.

External training data must be added by the project maintainer only after checking its exact license, terms, provenance, privacy implications, and permitted use. Each JSONL row must identify its source and license. Never include private repositories, credentials, personal information, or data without a clear right to use it.

## Evaluation

The project provides loss/perplexity diagnostics and a strict exact-match benchmark. Neither metric establishes semantic correctness or safe code generation. Meaningful coding evaluation requires diverse, held-out tasks and execution against hidden tests in an isolated environment.

No claim of parity with Claude, GPT, or other frontier systems is made. No verified coding-quality score is currently published.

## Limitations and risks

- The model is extremely small and trained on tiny sample data.
- It may produce incoherent, incorrect, insecure, or fabricated code.
- Byte tokenization is inefficient for long source files.
- It has no verified repository-scale reasoning capability.
- Static security review is heuristic and can miss issues or produce false positives.
- Generated code must be reviewed before use.
- The current patch workflow edits only a selected text file after explicit confirmation and a matching hash; it does not provide an execution sandbox.

## Privacy and runtime

The included inference path loads local checkpoints and does not call an external model API. Users remain responsible for the software environment and for protecting local files. Project inspection intentionally excludes common secret paths.

## Release requirements

Before any production claim, publish:
1. exact model configuration and training recipe;
2. dataset provenance and license manifest;
3. reproducible training/evaluation results;
4. held-out coding and debugging benchmark results;
5. security and privacy review;
6. model-weight license and checksum.
