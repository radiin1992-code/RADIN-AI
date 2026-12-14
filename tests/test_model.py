import torch

from radin_ai.model import TinyTransformer
from radin_ai.tokenizer import CharTokenizer


def test_tokenizer_round_trip():
    tokenizer = CharTokenizer.from_text("hello world")
    encoded = tokenizer.encode("hello")
    assert tokenizer.decode(encoded) == "hello"


def test_model_output_shape_and_causality_shape():
    model = TinyTransformer(vocab_size=20, width=32, heads=4, layers=2, context=16, dropout=0)
    tokens = torch.randint(0, 20, (2, 8))
    output = model(tokens)
    assert output.shape == (2, 8, 20)


def test_generation_adds_tokens():
    model = TinyTransformer(vocab_size=12, width=32, heads=4, layers=1, context=16, dropout=0)
    result = model.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=4)
    assert result.shape == (1, 7)


def test_generation_greedy_is_repeatable():
    model = TinyTransformer(vocab_size=12, width=32, heads=4, layers=1, context=16, dropout=0)
    prompt = torch.tensor([[1, 2, 3]])
    first = model.generate(prompt.clone(), max_new_tokens=5, temperature=0)
    second = model.generate(prompt.clone(), max_new_tokens=5, temperature=0)
    assert torch.equal(first, second)


def test_model_rejects_wrong_input_rank():
    model = TinyTransformer(vocab_size=12, width=32, heads=4, layers=1, context=16, dropout=0)
    try:
        model(torch.tensor([1, 2, 3]))
    except ValueError as error:
        assert "shape" in str(error)
    else:
        raise AssertionError("Expected invalid input shape to be rejected")


def test_generation_rejects_empty_prompt():
    model = TinyTransformer(vocab_size=12, width=32, heads=4, layers=1, context=16, dropout=0)
    try:
        model.generate(torch.empty((1, 0), dtype=torch.long))
    except ValueError as error:
        assert "non-empty" in str(error)
    else:
        raise AssertionError("Expected empty prompt to be rejected")


def test_byte_tokenizer_round_trip_for_unicode_and_code():
    from radin_ai.tokenizer import ByteTokenizer
    sample = "def سلام(x):\n    return x + 1"
    tokenizer = ByteTokenizer()
    assert tokenizer.decode(tokenizer.encode(sample)) == sample
    assert len(tokenizer.vocabulary) == 256


def test_future_tokens_do_not_change_earlier_logits():
    torch.manual_seed(7)
    model = TinyTransformer(vocab_size=20, width=32, heads=4, layers=2, context=16, dropout=0)
    model.eval()
    first = torch.tensor([[1, 2, 3, 4]])
    changed = torch.tensor([[1, 2, 3, 9]])
    with torch.no_grad():
        left = model(first)
        right = model(changed)
    assert torch.allclose(left[:, :3], right[:, :3], atol=1e-6)


def test_generate_restores_training_mode():
    model = TinyTransformer(vocab_size=12, width=32, heads=4, layers=1, context=16, dropout=0)
    model.train()
    model.generate(torch.tensor([[1, 2]]), max_new_tokens=1, temperature=0)
    assert model.training


def test_corpus_fingerprint_changes_when_training_text_changes():
    from radin_ai.train import corpus_fingerprint
    assert corpus_fingerprint("same") == corpus_fingerprint("same")
    assert corpus_fingerprint("same") != corpus_fingerprint("changed")


def test_tokenizer_save_load_supports_both_formats(tmp_path):
    from radin_ai.tokenizer import ByteTokenizer, load_tokenizer

    char_path = tmp_path / "char.json"
    char = CharTokenizer.from_text("sample")
    char.save(char_path)
    assert load_tokenizer(char_path).decode(char.encode("sample")) == "sample"

    byte_path = tmp_path / "byte.json"
    byte = ByteTokenizer()
    byte.save(byte_path)
    loaded = load_tokenizer(byte_path)
    assert loaded.decode(loaded.encode("سلام")) == "سلام"


def test_model_rejects_invalid_dropout():
    import pytest
    with pytest.raises(ValueError, match="dropout"):
        TinyTransformer(vocab_size=12, width=8, heads=2, layers=1, context=16, dropout=1.0)


def test_generation_rejects_invalid_sampling_settings():
    import pytest
    model = TinyTransformer(vocab_size=12, width=8, heads=2, layers=1, context=16)
    prompt = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="temperature"):
        model.generate(prompt, temperature=float("nan"))
    with pytest.raises(ValueError, match="top_k"):
        model.generate(prompt, top_k=0)


def test_pretraining_refuses_to_overwrite_existing_checkpoint(tmp_path):
    import pytest
    from radin_ai.train import train

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small training corpus with enough repeated text. " * 12,
                      encoding="utf-8")
    checkpoint = tmp_path / "existing.pt"
    checkpoint.write_bytes(b"preserve this checkpoint")
    with pytest.raises(FileExistsError, match="already exists"):
        train(str(corpus), str(checkpoint), steps=1, context=8,
              batch_size=1, width=8, heads=2, layers=1)
    assert checkpoint.read_bytes() == b"preserve this checkpoint"


def test_pretraining_rejects_non_finite_learning_rate(tmp_path):
    import pytest
    from radin_ai.train import train

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small training corpus with enough repeated text. " * 12,
                      encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid training settings"):
        train(str(corpus), str(tmp_path / "model.pt"), learning_rate=float("nan"))


def test_character_tokenizer_rejects_invalid_vocabulary_and_ids(tmp_path):
    import pytest
    from radin_ai.tokenizer import CharTokenizer, load_tokenizer

    with pytest.raises(ValueError, match="non-empty"):
        CharTokenizer([])
    with pytest.raises(ValueError, match="unique"):
        CharTokenizer(["a", "a"])
    tokenizer = CharTokenizer(["a", "b"])
    with pytest.raises(ValueError, match="outside"):
        tokenizer.decode([2])
    malformed = tmp_path / "broken.json"
    malformed.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid tokenizer"):
        load_tokenizer(malformed)


def test_byte_tokenizer_loader_checks_declared_vocabulary_size(tmp_path):
    import json
    import pytest
    from radin_ai.tokenizer import load_tokenizer

    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"type": "byte", "vocab_size": 12}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_tokenizer(path)



def test_byte_tokenizer_rejects_out_of_range_and_non_integer_ids():
    import pytest
    from radin_ai.tokenizer import ByteTokenizer

    tokenizer = ByteTokenizer()
    for invalid in ([256], [-1], [1.5], [True]):
        with pytest.raises(ValueError, match="outside"):
            tokenizer.decode(invalid)



def test_model_rejects_non_integer_and_out_of_vocabulary_tokens():
    import pytest
    model = TinyTransformer(vocab_size=12, width=8, heads=2, layers=1, context=16)
    with pytest.raises(ValueError, match="integer dtype"):
        model(torch.tensor([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="outside"):
        model(torch.tensor([[1, 12]]))
    with pytest.raises(ValueError, match="outside"):
        model.generate(torch.tensor([[-1, 2]]))


def test_generation_rejects_non_integer_sampling_limits():
    import pytest
    model = TinyTransformer(vocab_size=12, width=8, heads=2, layers=1, context=16)
    prompt = torch.tensor([[1, 2]])
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate(prompt, max_new_tokens=1.5)
    with pytest.raises(ValueError, match="top_k"):
        model.generate(prompt, top_k=1.5)



def test_tokenizer_save_does_not_overwrite_predictable_temp_files(tmp_path):
    from radin_ai.tokenizer import ByteTokenizer

    target = tmp_path / "vocab.json"
    old_temp = tmp_path / "vocab.json.tmp"
    old_temp.write_text("keep this unrelated file", encoding="utf-8")
    ByteTokenizer().save(target)
    assert old_temp.read_text(encoding="utf-8") == "keep this unrelated file"
    assert target.exists()
