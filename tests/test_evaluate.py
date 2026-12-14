import pytest
import torch

from radin_ai.evaluate import evaluate


def test_evaluate_rejects_non_positive_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        evaluate("unused.pt", "unused.txt", batch_size=0)


def test_evaluate_checkpoint_reports_language_model_metrics(tmp_path):
    from radin_ai.model import TinyTransformer
    from radin_ai.tokenizer import ByteTokenizer

    checkpoint = tmp_path / "tiny.pt"
    tokenizer = ByteTokenizer()
    model = TinyTransformer(vocab_size=256, width=16, heads=2, layers=1,
                            context=8, dropout=0)
    torch.save({"config": model.config, "state_dict": model.state_dict()}, checkpoint)
    tokenizer.save(checkpoint.with_suffix(".vocab.json"))
    corpus = tmp_path / "eval.txt"
    corpus.write_text("A small independent evaluation corpus for RADIN AI. " * 4,
                      encoding="utf-8")

    metrics = evaluate(str(checkpoint), str(corpus), batch_size=4)
    assert metrics["tokens"] > 0
    assert metrics["loss"] >= 0
    assert metrics["perplexity"] >= 1
