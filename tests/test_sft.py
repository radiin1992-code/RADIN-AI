import pytest

from radin_ai.sft import collate_batch, encode_example
from radin_ai.tokenizer import ByteTokenizer


def test_sft_masks_prompt_and_trains_completion():
    tokenizer = ByteTokenizer()
    record = {"prompt": "say hi", "completion": "hello"}
    inputs, targets = encode_example(record, tokenizer, context=128)
    prefix_length = len(tokenizer.encode("### User\nsay hi\n### Assistant\n"))
    assert len(inputs) == len(targets)
    assert all(value == -100 for value in targets[:prefix_length - 1])
    assert any(value != -100 for value in targets[prefix_length - 1:])


def test_sft_collation_pads_inputs_and_masks_padding():
    batch_x, batch_y = collate_batch([([1, 2, 3], [2, 3, 4]), ([5, 6], [6, 7])])
    assert batch_x.shape == (2, 3)
    assert batch_y.shape == (2, 3)
    assert batch_y[1, 2].item() == -100


def test_sft_training_smoke_saves_loadable_checkpoint(tmp_path):
    import json
    from radin_ai.cli import load_model
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return the number {i}.", "completion": f"def answer(): return {i}",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    checkpoint = tmp_path / "tiny-sft.pt"
    train_sft(str(dataset), str(checkpoint), steps=1, context=96, batch_size=1,
              width=8, heads=2, layers=1, learning_rate=1e-3)
    model, tokenizer = load_model(str(checkpoint), "cpu")
    assert model.config["vocab_size"] == 256
    assert tokenizer.decode(tokenizer.encode("RADIN")) == "RADIN"


def test_sft_can_initialize_from_matching_pretrained_checkpoint(tmp_path):
    import json
    import torch
    from radin_ai.model import TinyTransformer
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return number {i}.", "completion": f"def answer(): return {i}",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = {"vocab_size": 256, "width": 8, "heads": 2, "layers": 1,
              "context": 96, "dropout": 0.1}
    base = TinyTransformer(**config)
    base_path = tmp_path / "base.pt"
    torch.save({"config": base.config, "state_dict": base.state_dict(), "task": "pretraining"}, base_path)
    output = tmp_path / "finetuned.pt"
    train_sft(str(dataset), str(output), steps=1, context=96, batch_size=1,
              width=8, heads=2, layers=1, learning_rate=1e-3,
              init_checkpoint=str(base_path))
    saved = torch.load(output, map_location="cpu", weights_only=True)
    assert saved["task"] == "instruction_sft"
    assert saved["initial_checkpoint_sha256"]
    assert len(saved["tokenizer_sha256"]) == 64


def test_sft_rejects_mismatched_pretrained_checkpoint(tmp_path):
    import json
    import torch
    from radin_ai.model import TinyTransformer
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return {i}.", "completion": f"print({i})",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    base = TinyTransformer(vocab_size=256, width=8, heads=2, layers=1, context=64)
    base_path = tmp_path / "wrong.pt"
    torch.save({"config": base.config, "state_dict": base.state_dict()}, base_path)
    with pytest.raises(ValueError, match="configuration"):
        train_sft(str(dataset), str(tmp_path / "out.pt"), steps=1, context=96,
                  batch_size=1, width=8, heads=2, layers=1,
                  init_checkpoint=str(base_path))


def test_sft_resume_continues_step_counter_and_preserves_base_hash(tmp_path):
    import json
    import torch
    from radin_ai.model import TinyTransformer
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return number {i}.", "completion": f"def answer(): return {i}",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = {"vocab_size": 256, "width": 8, "heads": 2, "layers": 1,
              "context": 96, "dropout": 0.1}
    base = TinyTransformer(**config)
    base_path = tmp_path / "base.pt"
    torch.save({"config": base.config, "state_dict": base.state_dict()}, base_path)
    output = tmp_path / "sft.pt"
    train_sft(str(dataset), str(output), steps=1, context=96, batch_size=1,
              width=8, heads=2, layers=1, init_checkpoint=str(base_path))
    first = torch.load(output, map_location="cpu", weights_only=True)
    train_sft(str(dataset), str(output), steps=2, context=96, batch_size=1,
              width=8, heads=2, layers=1, resume=True)
    resumed = torch.load(output, map_location="cpu", weights_only=True)
    assert first["step"] == 1
    assert resumed["step"] == 3
    assert resumed["initial_checkpoint_sha256"] == first["initial_checkpoint_sha256"]
    assert "python_rng_state" in resumed
    assert "torch_rng_state" in resumed
    assert "cuda_rng_states" in resumed


def test_sft_refuses_to_overwrite_its_pretrained_input(tmp_path):
    import json
    import torch
    from radin_ai.model import TinyTransformer
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return {i}.", "completion": f"print({i})",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    config = {"vocab_size": 256, "width": 8, "heads": 2, "layers": 1,
              "context": 96, "dropout": 0.1}
    base = TinyTransformer(**config)
    base_path = tmp_path / "base.pt"
    torch.save({"config": base.config, "state_dict": base.state_dict()}, base_path)
    original = base_path.read_bytes()
    with pytest.raises(ValueError, match="must not overwrite"):
        train_sft(str(dataset), str(base_path), steps=1, context=96,
                  width=8, heads=2, layers=1, init_checkpoint=str(base_path))
    assert base_path.read_bytes() == original


def test_sft_refuses_to_overwrite_existing_output_without_resume(tmp_path):
    import json
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Return {i}.", "completion": f"print({i})",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    output = tmp_path / "existing.pt"
    output.write_bytes(b"keep this checkpoint")
    with pytest.raises(FileExistsError, match="already exists"):
        train_sft(str(dataset), str(output), steps=1, context=96,
                  width=8, heads=2, layers=1)
    assert output.read_bytes() == b"keep this checkpoint"


def test_sft_rejects_non_finite_learning_rate(tmp_path):
    from radin_ai.sft import train_sft

    with pytest.raises(ValueError, match="Invalid SFT training settings"):
        train_sft("missing.jsonl", str(tmp_path / "out.pt"), learning_rate=float("nan"))



def test_sft_resume_rejects_modified_tokenizer_sidecar(tmp_path):
    import json
    import torch
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Prompt {i}", "completion": f"Answer {i}",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                       encoding="utf-8")
    checkpoint = tmp_path / "sft.pt"
    kwargs = dict(steps=1, context=96, batch_size=1, width=8, heads=2, layers=1)
    train_sft(str(dataset), str(checkpoint), **kwargs)
    checkpoint.with_suffix(".vocab.json").write_text(
        '{"type":"byte","vocab_size":255}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Tokenizer file"):
        train_sft(str(dataset), str(checkpoint), resume=True, **kwargs)



def test_sft_checkpoint_save_preserves_unrelated_temp_file(tmp_path):
    import json
    from radin_ai.sft import train_sft

    rows = [
        {"prompt": f"Prompt {i}", "completion": f"Answer {i}",
         "source": "self-written test fixture", "license": "MIT"}
        for i in range(4)
    ]
    dataset = tmp_path / "train.jsonl"
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                       encoding="utf-8")
    checkpoint = tmp_path / "atomic-sft.pt"
    unrelated = tmp_path / "atomic-sft.pt.tmp"
    unrelated.write_text("do not touch", encoding="utf-8")
    train_sft(str(dataset), str(checkpoint), steps=1, context=96,
              batch_size=1, width=8, heads=2, layers=1)
    assert unrelated.read_text(encoding="utf-8") == "do not touch"
    assert checkpoint.exists()
