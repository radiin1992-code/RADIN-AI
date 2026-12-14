from radin_ai.cli import build_chat_prompt, clean_chat_completion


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
