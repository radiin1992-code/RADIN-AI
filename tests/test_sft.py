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
    dataset.write_text("\\n".join(json.dumps(row) for row in rows) + "\\n", encoding="utf-8")
    checkpoint = tmp_path / "tiny-sft.pt"
    train_sft(str(dataset), str(checkpoint), steps=1, context=96, batch_size=1,
              width=8, heads=2, layers=1, learning_rate=1e-3)
    model, tokenizer = load_model(str(checkpoint), "cpu")
    assert model.config["vocab_size"] == 256
    assert tokenizer.decode(tokenizer.encode("RADIN")) == "RADIN"
