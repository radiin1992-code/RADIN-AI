import torch

from radin_ai.train import train


def test_pretraining_checkpoint_resumes_with_optimizer_and_rng_state(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small repeated corpus for a tiny training smoke test. " * 8,
                      encoding="utf-8")
    checkpoint = tmp_path / "model.pt"

    train(str(corpus), str(checkpoint), steps=1, context=8, batch_size=1,
          width=8, heads=2, layers=1, dropout=0.0, eval_interval=1)
    first = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert first["step"] == 1
    assert "optimizer_state" in first
    assert "torch_rng_state" in first
    assert "cuda_rng_states" in first
    assert len(first["tokenizer_sha256"]) == 64

    train(str(corpus), str(checkpoint), steps=1, context=8, batch_size=1,
          width=8, heads=2, layers=1, dropout=0.0, eval_interval=1, resume=True)
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert resumed["step"] == 2



def test_pretraining_resume_rejects_modified_tokenizer_sidecar(tmp_path):
    import pytest

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Another small repeated corpus for tokenizer integrity. " * 8,
                      encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    kwargs = dict(steps=1, context=8, batch_size=1, width=8, heads=2,
                  layers=1, dropout=0.0, eval_interval=1)
    train(str(corpus), str(checkpoint), **kwargs)
    vocab = checkpoint.with_suffix(".vocab.json")
    vocab.write_text('{"type":"byte","vocab_size":255}', encoding="utf-8")
    with pytest.raises(ValueError, match="Tokenizer file"):
        train(str(corpus), str(checkpoint), resume=True, **kwargs)



def test_pretraining_checkpoint_save_preserves_unrelated_temp_file(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("A small repeated corpus for atomic checkpoint writing. " * 8,
                      encoding="utf-8")
    checkpoint = tmp_path / "atomic.pt"
    unrelated = tmp_path / "atomic.pt.tmp"
    unrelated.write_text("do not touch", encoding="utf-8")
    train(str(corpus), str(checkpoint), steps=1, context=8, batch_size=1,
          width=8, heads=2, layers=1, dropout=0.0, eval_interval=1)
    assert unrelated.read_text(encoding="utf-8") == "do not touch"
    assert checkpoint.exists()
