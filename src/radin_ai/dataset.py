"""Validate provenance-aware JSONL training data and build a text corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

ALLOWED_LICENSES = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC",
    "CC0-1.0", "CC-BY-4.0", "Unlicense", "Public-Domain",
}
SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]


def validate_jsonl(path: str | Path, allowed_licenses: set[str] | None = None) -> dict:
    allowed = ALLOWED_LICENSES if allowed_licenses is None else allowed_licenses
    seen = set()
    license_counts = Counter()
    accepted = []
    errors = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_number}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(item, dict):
            errors.append(f"line {line_number}: record must be a JSON object")
            continue
        required = ("prompt", "completion", "source", "license")
        missing = [key for key in required if not isinstance(item.get(key), str) or not item[key].strip()]
        if missing:
            errors.append(f"line {line_number}: missing non-empty fields: {', '.join(missing)}")
            continue
        license_id = item["license"].strip()
        if license_id not in allowed:
            errors.append(f"line {line_number}: license is not allowlisted: {license_id}")
            continue
        prompt, completion = item["prompt"].strip(), item["completion"].strip()
        searchable_metadata = "\n".join(
            item[key] for key in ("prompt", "completion", "source", "license")
        )
        if any(pattern.search(searchable_metadata) for pattern in SECRET_PATTERNS):
            errors.append(f"line {line_number}: possible secret detected; record rejected")
            continue
        digest = (prompt, completion)
        if digest in seen:
            errors.append(f"line {line_number}: duplicate prompt/completion pair")
            continue
        seen.add(digest)
        accepted.append({"prompt": prompt, "completion": completion,
                         "source": item["source"].strip(), "license": license_id})
        license_counts[license_id] += 1
    return {"accepted": accepted, "errors": errors, "license_counts": dict(license_counts)}


def build_corpus(input_path: str | Path, output_path: str | Path) -> dict:
    report = validate_jsonl(input_path)
    if report["errors"]:
        raise ValueError("Dataset rejected: " + "; ".join(report["errors"][:8]))
    if not report["accepted"]:
        raise ValueError("Dataset contains no accepted records")
    chunks = []
    manifest_records = []
    for item in report["accepted"]:
        sample = item["prompt"] + "\n" + item["completion"]
        digest = hashlib.sha256(sample.encode("utf-8")).hexdigest()
        manifest_records.append({
            "source": item["source"], "license": item["license"], "sha256": digest
        })
        chunks.append("### User\n" + item["prompt"] + "\n### Assistant\n" +
                      item["completion"] + "\n<|end_example|>\n")
    output = Path(output_path)
    manifest = output.with_suffix(output.suffix + ".manifest.json")
    source = Path(input_path).resolve()
    if output.resolve() == source or manifest.resolve() == source:
        raise ValueError("Corpus output and manifest must not overwrite the source dataset")
    if output.exists() or manifest.exists():
        raise FileExistsError("Corpus output or provenance manifest already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(
        {"records": manifest_records}, indent=2, ensure_ascii=False
    )
    temporary_paths: list[Path] = []
    try:
        for destination in (output, manifest):
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
            )
            os.close(descriptor)
            temporary_paths.append(Path(temporary_name))
        temporary_output, temporary_manifest = temporary_paths
        temporary_output.write_text("\n".join(chunks), encoding="utf-8")
        temporary_manifest.write_text(manifest_text, encoding="utf-8")
        os.link(temporary_manifest, manifest)
        try:
            os.link(temporary_output, output)
        except Exception:
            manifest.unlink(missing_ok=True)
            raise
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    return {"records": len(chunks), "output": str(output), "manifest": str(manifest),
            "license_counts": report["license_counts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSONL file with prompt, completion, source, license")
    parser.add_argument("--build", help="Write accepted records to this UTF-8 corpus path")
    args = parser.parse_args()
    report = validate_jsonl(args.input)
    print(f"accepted: {len(report['accepted'])}")
    print(f"rejected: {len(report['errors'])}")
    for license_id, count in sorted(report["license_counts"].items()):
        print(f"license {license_id}: {count}")
    for error in report["errors"][:20]:
        print(f"ERROR: {error}")
    if args.build:
        if report["errors"]:
            raise SystemExit("Refusing to build a corpus while rejected records remain")
        result = build_corpus(args.input, args.build)
        print(f"wrote {result['records']} records to {result['output']}")
        print(f"wrote provenance manifest to {result['manifest']}")


if __name__ == "__main__":
    main()
