import json
import pytest

from radin_ai.benchmark import normalize_answer, run_benchmark


def test_normalize_answer_ignores_case_and_extra_whitespace():
    assert normalize_answer("  Hello\n WORLD ") == "hello world"


def test_benchmark_rejects_malformed_jsonl(tmp_path):
    data = tmp_path / "bench.jsonl"
    data.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        run_benchmark("unused.pt", str(data))


def test_benchmark_rejects_empty_dataset(tmp_path):
    data = tmp_path / "bench.jsonl"
    data.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        run_benchmark("unused.pt", str(data))


def test_benchmark_generates_and_writes_a_report(tmp_path):
    import torch
    from radin_ai.model import TinyTransformer
    from radin_ai.tokenizer import ByteTokenizer

    checkpoint = tmp_path / "tiny.pt"
    tokenizer = ByteTokenizer()
    model = TinyTransformer(vocab_size=256, width=16, heads=2, layers=1,
                            context=16, dropout=0)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, checkpoint)
    tokenizer.save(checkpoint.with_suffix(".vocab.json"))
    data = tmp_path / "bench.jsonl"
    data.write_text(json.dumps({"prompt": "Answer:", "reference": "x"}) + "\n",
                    encoding="utf-8")
    report_path = tmp_path / "reports" / "result.json"

    result = run_benchmark(str(checkpoint), str(data), max_new_tokens=2,
                           report_path=str(report_path))
    assert result["examples"] == 1
    assert 0 <= result["exact_match_accuracy"] <= 1
    assert report_path.exists()


def test_benchmark_rejects_non_finite_temperature(tmp_path):
    data = tmp_path / "bench.jsonl"
    data.write_text(json.dumps({"prompt": "hello", "reference": "world"}) + "\\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        run_benchmark("unused.pt", str(data), temperature=float("nan"))



def test_benchmark_report_refuses_to_overwrite_dataset(tmp_path):
    data = tmp_path / "bench.jsonl"
    data.write_text(json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
                    encoding="utf-8")
    original = data.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint or dataset"):
        run_benchmark("unused.pt", str(data), report_path=str(data))
    assert data.read_text(encoding="utf-8") == original


def test_benchmark_report_refuses_to_overwrite_existing_file(tmp_path, monkeypatch):
    import radin_ai.benchmark as benchmark

    data = tmp_path / "bench.jsonl"
    data.write_text(json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
                    encoding="utf-8")
    target = tmp_path / "result.json"
    target.write_text("keep this", encoding="utf-8")

    class DummyModel:
        def generate(self, prompt, **kwargs):
            return prompt

    from radin_ai.tokenizer import ByteTokenizer
    monkeypatch.setattr(benchmark, "load_model", lambda *_: (DummyModel(), ByteTokenizer()))
    with pytest.raises(FileExistsError, match="already exists"):
        run_benchmark("unused.pt", str(data), max_new_tokens=1, report_path=str(target))
    assert target.read_text(encoding="utf-8") == "keep this"



def test_benchmark_rejects_non_integer_token_limit(tmp_path):
    data = tmp_path / "bench.jsonl"
    data.write_text(json.dumps({"prompt": "hello", "reference": "world"}) + "\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="positive integer"):
        run_benchmark("unused.pt", str(data), max_new_tokens=1.5)
