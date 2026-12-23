"""Stage C: UltraChat SFT sample builder tests.

The SFT samples must (a) render conversations in the same format the model's
chat template produces, (b) score ONLY assistant content bytes (prompt bytes
get label -100 but remain available as conditioning), and (c) produce fixed
[block_size, 3] pixel/label pairs.
"""
import pytest
import torch

from experiments.stage_c_sft import build_sft_sample, render_conversation


MSGS = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "It is 4."},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "It is 6."},
]


def test_render_conversation_matches_chat_format():
    text, mask = render_conversation(MSGS)
    assert text.startswith("user: What is 2+2?\nassistant: It is 4.\n")
    assert text.endswith("user: And 3+3?\nassistant: It is 6.\nassistant: ")
    # The mask marks exactly the assistant content bytes.
    scored = "".join(ch for ch, m in zip(text, mask) if m)
    assert "It is 4." in scored and "It is 6." in scored
    assert "What is 2+2?" not in scored
    assert "user:" not in scored and "assistant:" not in scored
    assert len(scored) == sum(mask)


def test_build_sft_sample_shapes_and_masking():
    sample = build_sft_sample(MSGS, block_size=32)
    assert sample["pixel_values"].shape == (32, 3)
    assert sample["labels"].shape == (32, 3)
    assert sample["pixel_values"].dtype == torch.float32
    assert sample["labels"].dtype == torch.long
    # Padding region: zero pixels, ignored labels.
    raw = "".join(chr(b) for b in render_conversation(MSGS)[0].encode("utf-8"))
    n_pixels = (len(raw) + 2) // 3
    assert n_pixels < 32
    pad_labels = sample["labels"][n_pixels:]
    assert (pad_labels == -100).all()
    # Scored region contains only assistant bytes; prompt bytes are -100.
    labels_flat = sample["labels"][:n_pixels].reshape(-1).tolist()
    pixels_flat = sample["pixel_values"][:n_pixels].reshape(-1).tolist()
    scored_bytes = [b for b, lab in zip(pixels_flat, labels_flat) if lab != -100]
    assert scored_bytes and all(32 <= b < 127 for b in scored_bytes)
    joined = bytes(int(b) for b in scored_bytes).decode("utf-8", errors="replace")
    assert "It is 4." in joined or "It is" in joined


def test_build_sft_sample_truncates_long_conversations():
    long_msgs = [{"role": "user", "content": "x" * 500},
                 {"role": "assistant", "content": "y" * 500}]
    sample = build_sft_sample(long_msgs, block_size=8)
    assert sample["pixel_values"].shape == (8, 3)
    # Truncation keeps scored assistant bytes near the end of the window.
    assert (sample["labels"] != -100).any()


def test_build_sft_sample_rejects_unscored_conversations():
    with pytest.raises(ValueError, match="assistant"):
        build_sft_sample([{"role": "user", "content": "hello"}], block_size=8)