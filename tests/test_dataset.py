import json

import pytest

from radin_ai.dataset import build_corpus, validate_jsonl


def test_dataset_validator_accepts_provenance_and_rejects_unknown_license(tmp_path):
    source = tmp_path / "records.jsonl"
    rows = [
        {"prompt": "Write a function", "completion": "def f(): return 1",
         "source": "original example", "license": "MIT"},
        {"prompt": "bad", "completion": "sample", "source": "unknown", "license": "NOASSERTION"},
    ]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = validate_jsonl(source)
    assert len(report["accepted"]) == 1
    assert len(report["errors"]) == 1


def test_dataset_validator_rejects_possible_secrets(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "token", "completion": "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
           "source": "test fixture", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    assert validate_jsonl(source)["accepted"] == []


def test_corpus_builder_writes_corpus_and_manifest(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world", "source": "self-written", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    target = tmp_path / "corpus.txt"
    result = build_corpus(source, target)
    assert result["records"] == 1
    assert "### User" in target.read_text(encoding="utf-8")
    manifest = target.with_suffix(target.suffix + ".manifest.json")
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert metadata["records"][0]["license"] == "MIT"
    assert metadata["records"][0]["source"] == "self-written"


def test_corpus_builder_rejects_bad_dataset(tmp_path):
    source = tmp_path / "records.jsonl"
    source.write_text('{"prompt":"x","completion":"y","source":"z","license":"UNKNOWN"}', encoding="utf-8")
    with pytest.raises(ValueError):
        build_corpus(source, tmp_path / "corpus.txt")




def test_dataset_validator_honors_an_explicit_empty_license_allowlist(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world",
           "source": "self-written", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    report = validate_jsonl(source, allowed_licenses=set())
    assert report["accepted"] == []
    assert "license is not allowlisted" in report["errors"][0]


def test_corpus_builder_refuses_to_overwrite_existing_outputs(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world",
           "source": "self-written", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    target = tmp_path / "corpus.txt"
    target.write_text("keep this", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_corpus(source, target)
    assert target.read_text(encoding="utf-8") == "keep this"


def test_corpus_builder_refuses_to_overwrite_source_dataset(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world",
           "source": "self-written", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="must not overwrite"):
        build_corpus(source, source)
    assert json.loads(source.read_text(encoding="utf-8"))["prompt"] == "hello"



def test_dataset_validator_scans_provenance_fields_for_secrets(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world",
           "source": "token ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
           "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    report = validate_jsonl(source)
    assert report["accepted"] == []
    assert "possible secret" in report["errors"][0]



def test_corpus_builder_does_not_touch_predictable_tmp_files(tmp_path):
    source = tmp_path / "records.jsonl"
    row = {"prompt": "hello", "completion": "world",
           "source": "self-written", "license": "MIT"}
    source.write_text(json.dumps(row), encoding="utf-8")
    target = tmp_path / "corpus.txt"
    old_output_tmp = tmp_path / "corpus.txt.tmp"
    old_manifest_tmp = tmp_path / "corpus.txt.manifest.json.tmp"
    old_output_tmp.write_text("preserve output temp", encoding="utf-8")
    old_manifest_tmp.write_text("preserve manifest temp", encoding="utf-8")

    build_corpus(source, target)

    assert old_output_tmp.read_text(encoding="utf-8") == "preserve output temp"
    assert old_manifest_tmp.read_text(encoding="utf-8") == "preserve manifest temp"
