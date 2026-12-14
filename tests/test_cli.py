from radin_ai.cli import build_chat_prompt, clean_chat_completion, fit_chat_prompt
from radin_ai.tokenizer import ByteTokenizer


def test_chat_prompt_uses_instruction_finetuning_format():
    prompt = build_chat_prompt([("hello", "hi")], "write code")
    assert prompt == "### User\nhello\n### Assistant\nhi\n### User\nwrite code\n### Assistant\n"


def test_chat_prompt_preserves_multiple_turn_order():
    prompt = build_chat_prompt([("one", "first"), ("two", "second")], "three")
    assert prompt.index("one") < prompt.index("first") < prompt.index("two") < prompt.index("second") < prompt.index("three")


def test_chat_completion_stops_at_next_turn_marker():
    assert clean_chat_completion("answer\n### User\nnext question") == "answer"


def test_chat_completion_stops_at_end_example_marker():
    assert clean_chat_completion("answer\n<|end_example|>\nnoise") == "answer"



def test_long_chat_message_keeps_role_markers_and_latest_request_text():
    tokenizer = ByteTokenizer()
    history = []
    ids = fit_chat_prompt(history, "A" * 500 + "LATEST", tokenizer, context=64)
    rendered = tokenizer.decode(ids)
    assert rendered.startswith("### User\n")
    assert rendered.endswith("\n### Assistant\n")
    assert "LATEST" in rendered
    assert len(ids) < 64


def test_chat_prompt_discards_old_turns_before_truncating_current_request():
    tokenizer = ByteTokenizer()
    history = [("old question " * 8, "old answer " * 8), ("recent", "response")]
    ids = fit_chat_prompt(history, "current request", tokenizer, context=128)
    rendered = tokenizer.decode(ids)
    assert "current request" in rendered
    assert "recent" in rendered or "old question" not in rendered
    assert len(ids) < 128


def test_fitting_chat_prompt_does_not_mutate_saved_history():
    tokenizer = ByteTokenizer()
    history = [("old question " * 8, "old answer " * 8), ("recent", "response")]
    original = list(history)
    fit_chat_prompt(history, "current request", tokenizer, context=128)
    assert history == original



def test_cli_rejects_non_finite_temperature(monkeypatch):
    import pytest
    from radin_ai.cli import main

    monkeypatch.setattr("sys.argv", [
        "radin", "chat", "--checkpoint", "missing.pt", "--temperature", "nan"
    ])
    with pytest.raises(SystemExit):
        main()



def test_load_model_rejects_tokenizer_file_mismatch(tmp_path):
    import pytest
    import torch
    from radin_ai.cli import load_model
    from radin_ai.model import TinyTransformer

    checkpoint = tmp_path / "model.pt"
    tokenizer = ByteTokenizer()
    model = TinyTransformer(vocab_size=256, width=8, heads=2, layers=1,
                            context=16, dropout=0)
    torch.save({
        "config": model.config,
        "state_dict": model.state_dict(),
        "tokenizer_sha256": "0" * 64,
    }, checkpoint)
    tokenizer.save(checkpoint.with_suffix(".vocab.json"))
    with pytest.raises(ValueError, match="fingerprint"):
        load_model(str(checkpoint), "cpu")


def test_load_model_rejects_tokenizer_vocabulary_size_mismatch(tmp_path):
    import json
    import pytest
    import torch
    from radin_ai.cli import load_model
    from radin_ai.model import TinyTransformer

    checkpoint = tmp_path / "model.pt"
    model = TinyTransformer(vocab_size=256, width=8, heads=2, layers=1,
                            context=16, dropout=0)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, checkpoint)
    checkpoint.with_suffix(".vocab.json").write_text(json.dumps(["a", "b"]),
                                                       encoding="utf-8")
    with pytest.raises(ValueError, match="vocabulary size"):
        load_model(str(checkpoint), "cpu")
