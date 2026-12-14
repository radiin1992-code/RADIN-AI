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
