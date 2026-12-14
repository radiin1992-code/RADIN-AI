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
