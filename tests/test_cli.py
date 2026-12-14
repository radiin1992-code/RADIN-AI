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



def test_cli_rejects_non_finite_temperature(monkeypatch):
    import pytest
    from radin_ai.cli import main

    monkeypatch.setattr("sys.argv", [
        "radin", "chat", "--checkpoint", "missing.pt", "--temperature", "nan"
    ])
    with pytest.raises(SystemExit):
        main()
