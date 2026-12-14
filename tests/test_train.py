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

    train(str(corpus), str(checkpoint), steps=1, context=8, batch_size=1,
          width=8, heads=2, layers=1, dropout=0.0, eval_interval=1, resume=True)
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert resumed["step"] == 2
