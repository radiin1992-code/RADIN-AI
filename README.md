# RADIN AI

An independent, local-first AI coding-assistant research project. Runtime inference is designed to use a model trained and run locally; no hosted model API is called.

**Honest status:** this is an early research foundation, not a Claude-level coding assistant. The included Transformer and sample corpus are far too small for useful general coding ability. Frontier-level coding requires much larger licensed datasets, substantial compute, post-training, tool-use engineering, and rigorous evaluations.

## Current implementation

- Decoder-only Transformer implemented in PyTorch, with causal attention, top-k sampling, and strict input token/range validation.
- UTF-8 byte tokenizer (default) and validated legacy character tokenizer, with atomic vocabulary saves.
- Configurable training, train/validation loss reporting, checkpoint resume, corpus/tokenizer fingerprint checks, and atomic checkpoint writes.
- Supervised fine-tuning from matching pretrained checkpoints, prompt-masked completion loss, resumable SFT checkpoints, and overwrite protection.
- Local checkpoint inference through a multi-turn terminal chat using the instruction fine-tuning prompt format, bounded conversation history, and clear/exit commands.
- Checkpoint evaluation using loss and perplexity.
- Local JSONL prompt/reference generation benchmark with saved, explicitly limited exact-match reports; report exports refuse to overwrite their input dataset, checkpoint, or an existing report.
- JSONL dataset validation for provenance, allowlisted licenses, duplicates, malformed records, and common exposed-secret patterns.
- Corpus export with a companion source/license/hash manifest, unique temporary files, and no-clobber output creation.
- Read-only project file inventory, ranked source search, bounded context retrieval, and review-only diff proposals, with traversal, symlink, secret-path, and size-limit protections.
- Conservative static Python security review for dynamic execution, risky subprocess calls, unsafe deserialization, YAML loading, syntax errors, and credential-shaped strings.
- GitHub Actions test workflow.

## Quick start

Requires Python 3.10+ and PyTorch 2.1+.

```bash
python -m venv .venv
# Activate the environment, then:
pip install -e ".[dev]"
radin-sft --data data/sample_instructions.jsonl --out checkpoints/radin-sft.pt --steps 20 --context 128 --width 32 --heads 4 --layers 2
radin chat --checkpoint checkpoints/radin-sft.pt --max-new-tokens 160 --temperature 0.8
pytest
```

The sample corpus is a tiny smoke-test dataset. The repository also includes 43 original curated instruction examples across Python, JavaScript, SQL, HTML, and CSS. These examples help exercise the pipeline but are far too small to create a capable assistant. They do not create a capable assistant. The quick-start SFT settings are deliberately tiny so they can be tested on a CPU; they are not useful model training settings.

## Training and evaluation

The default UTF-8 byte tokenizer can represent source code and multilingual text without unknown characters. The legacy character tokenizer remains available.

```bash
python -m radin_ai.train --text data/curated-corpus.txt --out checkpoints/coding.pt --steps 1000 --tokenizer byte
python -m radin_ai.train --text data/curated-corpus.txt --out checkpoints/coding.pt --steps 1000 --tokenizer byte --resume
radin-eval --checkpoint checkpoints/coding.pt --text data/evaluation.txt
```

Resuming requires the exact same training corpus and model configuration. Checkpoints preserve optimizer and random-number-generator state so resumed training continues with reproducible sampling on the same hardware/software setup. Perplexity is a language-model diagnostic, not a coding-quality score.

Supervised instruction fine-tuning masks prompt tokens and calculates loss on assistant completions only:

```bash
# Pretrain first; keep architecture settings identical for SFT.
python -m radin_ai.train --text data/curated-corpus.txt --out checkpoints/coding-base.pt --steps 10000 --context 256 --width 128 --heads 4 --layers 4
radin-sft --data data/curated.jsonl --out checkpoints/radin-sft.pt --steps 3000 --context 256 --width 128 --heads 4 --layers 4 --init-checkpoint checkpoints/coding-base.pt
# Continue an interrupted SFT run with the same dataset and settings.
radin-sft --data data/curated.jsonl --out checkpoints/radin-sft.pt --steps 1000 --context 256 --width 128 --heads 4 --layers 4 --resume
```

The SFT dataset must contain at least two accepted records and fit the configured context window. SFT can initialize from a matching pretrained byte-tokenizer checkpoint; model dimensions and context must match exactly. SFT runs can also resume from their own checkpoint, but only with the exact same dataset fingerprint and model configuration; optimizer and random-number-generator states are restored when present. The quick-start sample command trains from scratch, while serious experiments should pretrain on a curated corpus first.

## Curated training data

Training examples use JSONL records with non-empty `prompt`, `completion`, `source`, and `license` fields.

```bash
radin-data data/curated.jsonl
radin-data data/curated.jsonl --build data/curated-corpus.txt
```

The builder refuses to proceed if any row is rejected and writes a companion provenance manifest containing each source, license, and content hash. The built-in license allowlist is a conservative project policy, not legal advice. Review the exact terms for every dataset. Never include private code, credentials, personal records, or material without a clear right to use it.

## Coding benchmark

Create a JSONL file with one prompt/reference pair per line:

```json
{"id":"python-add","prompt":"Write a Python function that adds two numbers.","reference":"def add(a, b): return a + b"}
```

Run the local generation benchmark and save a machine-readable report:

```bash
radin-bench --checkpoint checkpoints/coding.pt --data data/benchmark.jsonl --max-new-tokens 96 --report reports/coding-benchmark.json
```

The current metric is strict normalized exact match. It is intentionally not presented as a semantic correctness score; meaningful coding evaluation must also run generated patches against hidden tests in a sandbox.

Project access excludes common secret filenames (including environment files), generated folders, and symlinks escaping the project root. Direct reads and patch writes reject sensitive paths; patch application also rejects symbolic-link targets.

## Local project inspection

```bash
radin project files --root /path/to/project
radin project context --root /path/to/project --query "authentication login session"
radin project review --root /path/to/project
radin project diff --root /path/to/project --path src/app.py --replacement /tmp/app.py
```

The static review is a heuristic, not a proof of safety; it can miss vulnerabilities and may report false positives. Project inventory, search, context retrieval, review, and diff generation are read-only. The separate apply command can replace one existing text file only after explicit confirmation and a matching SHA-256 review hash. It creates a backup and never executes project commands.

To apply a reviewed replacement, first inspect the diff and compute the current file hash:

```bash
sha256sum src/app.py
radin project diff --root . --path src/app.py --replacement /tmp/app.py
radin project apply --root . --path src/app.py --replacement /tmp/app.py --expected-sha256 <reviewed-sha256> --confirm
```

Applying requires the explicit `--confirm` flag and the exact SHA-256 of the reviewed original file. A content-addressed backup is saved under `.radin-backups/`; if the file changed after review, the operation refuses to overwrite it. This applies only the selected text file and never runs code or shell commands.

## Roadmap

1. [x] Initial Transformer, local training, and inference.
2. [x] Byte tokenizer, validation metrics, resumable checkpoints.
3. [x] Dataset provenance checks and manifest generation.
4. [x] Read-only project indexing and bounded context retrieval.
5. [x] Baseline instruction fine-tuning with pretrained initialization and resume.
6. [ ] Curated coding dataset with verified provenance and broad coverage.
7. [ ] Published coding, debugging, and repository-level benchmarks.
8. [x] Approval-gated single-file patch application with backups and stale-file protection; [ ] isolated test execution.
9. [ ] Quantized inference and Android-friendly interface.

## Safety

Generated code is untrusted. RADIN must not silently run shell commands, install dependencies, access secrets, or overwrite project files. Any future execution feature must use an isolated sandbox and explicit user approval.

## Internet-connected Android app

The Android client lives in `android/` and talks to the hosted HTTP API. The API is in `src/radin_ai/api.py`; install it with `pip install -e ".[api]"` and run it with:

```bash
RADIN_CHECKPOINT=/absolute/path/to/trained-checkpoint.pt uvicorn radin_ai.api:app --host 0.0.0.0 --port 10000
```

The checkpoint must be trained first and its matching `.vocab.json` sidecar must be present. Without a trained checkpoint, `/health` reports `setup_required` and `/chat` returns HTTP 503; the app does not pretend an untrained model is intelligent. The API can bootstrap a missing checkpoint from the project's pinned experimental GitHub release. It downloads only the allowlisted checkpoint and vocabulary files over HTTPS, verifies both against `SHA256SUMS.json`, enforces size limits, and installs them atomically before loading. The release workflow updates that experimental release after a successful training run. Set `RADIN_CHECKPOINT` to the host's checkpoint path (the Render Blueprint uses `/app/checkpoints/radin.pt`). The Android app asks for the hosted HTTPS API URL on first launch and remembers it on the device. The host still needs outbound access to GitHub Releases; the model is experimental and the service must report `ready` before chat is considered available.

A debug APK is built by the **Android APK** GitHub Actions workflow. Open the latest successful workflow run, then download the `RADIN-AI-debug-apk` artifact. Artifacts expire after 14 days. This is a debug build, not a Play Store release.

## Model documentation

See [MODEL_CARD.md](MODEL_CARD.md) for intended use, training-data policy, evaluation limits, and release requirements.

## License

Original source code: MIT. Model weights and training datasets require separate provenance and license records.


## Reproducible checkpoint training workflow

A GitHub Actions workflow runs automatically when `data/curated.jsonl` or the training workflow changes. It can also be started manually at **Actions → Train RADIN Checkpoint → Run workflow**, where the dataset and step counts can be configured. The current repository includes 43 original instruction records with non-empty `prompt`, `completion`, `source`, and `license` fields. Only the repository's conservative license allowlist is accepted. Verify every source's actual terms and provenance yourself; an allowlisted identifier does not prove that a dataset is correctly licensed.

The workflow rejects malformed rows, duplicates, common exposed-secret patterns, missing datasets, and the repository's tiny smoke-test instruction file. It then runs a small CPU pretraining pass, instruction fine-tunes the same architecture, checks that the checkpoint and tokenizer fingerprints match, and publishes a 14-day `RADIN-trained-checkpoint` artifact with SHA-256 metadata and a source/license manifest. It also updates the pinned `radin-experimental` GitHub prerelease with the verified checkpoint files, which the hosted API can fetch at startup.

**Important:** this creates an experimental, small research checkpoint only. It does not create a Claude-level assistant, and a successful workflow does not establish coding quality. The checkpoint is still an experimental research model, not a capable general assistant. Render's filesystem is ephemeral on the free plan, so the API bootstrap re-downloads the pinned release after restarts; it verifies hashes before loading. Do not treat `/health` as ready until the hosted service successfully downloads, verifies, and loads the checkpoint.
