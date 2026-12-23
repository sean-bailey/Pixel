"""Phase 2: corpus-aware data pipeline (plan section 5).

Packing with BOS/EOS, deduplication, reproducible train/val splits, encoding
round trips, and window-count consistency for packed byte streams.
"""
import pytest
import torch

from pixel.data import TextDataset, deduplicate, pack_documents, train_val_split
from pixel.encoding import decode_pixels, encode_text


DOCS = [
    "the quick brown fox",
    "jumps over the lazy dog",
    "the quick brown fox",  # exact duplicate
    "utf-8: émojis ünïcode çà",
    "x",
]


def test_pack_documents_inserts_bos_eos_around_every_doc():
    stream = pack_documents(["abc", "de"], bos=2, eos=3)
    assert stream == bytes([2]) + b"abc" + bytes([3]) + bytes([2]) + b"de" + bytes([3])


def test_pack_documents_rejects_empty_inputs():
    with pytest.raises(ValueError, match="empty"):
        pack_documents([])
    with pytest.raises(ValueError, match="empty"):
        pack_documents(["ok", ""])


def test_deduplicate_removes_repeats_and_preserves_order():
    unique = deduplicate(DOCS)
    assert unique == ["the quick brown fox", "jumps over the lazy dog",
                      "utf-8: émojis ünïcode çà", "x"]
    assert len(deduplicate([])) == 0


def test_train_val_split_is_reproducible_and_disjoint():
    docs = [f"document number {i} with some text" for i in range(100)]
    train_a, val_a = train_val_split(docs, seed=1234, val_fraction=0.1)
    train_b, val_b = train_val_split(docs, seed=1234, val_fraction=0.1)
    assert train_a == train_b and val_a == val_b
    assert set(train_a).isdisjoint(val_a)
    assert len(train_a) + len(val_a) == len(docs)
    assert abs(len(val_a) / len(docs) - 0.1) <= 0.02
    # A different seed produces a different split.
    _, val_c = train_val_split(docs, seed=999, val_fraction=0.1)
    assert val_c != val_a


def test_train_val_split_validates_fraction():
    docs = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="val_fraction"):
        train_val_split(docs, seed=0, val_fraction=0.0)
    with pytest.raises(ValueError, match="val_fraction"):
        train_val_split(docs, seed=0, val_fraction=1.0)


def test_packed_stream_round_trips_through_encoding():
    stream = pack_documents(deduplicate(DOCS))
    pixels = encode_text(stream.decode("utf-8", errors="surrogateescape"))
    # Round trip through the pixel encoding preserves every byte of the stream.
    raw = pixels.reshape(-1).tolist()
    trimmed = bytes(b for b in raw)
    # Encoding pads to a multiple of 3; compare against the padded original.
    padded = stream + b"\x00" * (-len(stream) % 3)
    assert trimmed[: len(padded)] == padded


def test_packed_stream_window_count_matches_text_dataset():
    stream = pack_documents(deduplicate(DOCS))
    block_size = 8
    dataset = TextDataset(bytes(stream), block_size=block_size, stride=block_size - 1)
    # Every window start is stride*3 bytes in; the dataset must cover the stream.
    assert len(dataset) >= 1
    last = dataset[len(dataset) - 1]
    assert last["pixel_values"].shape == (block_size, 3)
    # The first window contains exactly the packed bytes at its offset.
    first = dataset[0]
    window_bytes = block_size * 3
    assert first["pixel_values"].reshape(-1).tolist() == list(stream[:window_bytes])


def test_text_dataset_accepts_raw_byte_streams():
    raw = b"hello world bytes"
    dataset = TextDataset(raw, block_size=4, stride=3)
    other = TextDataset(bytearray(raw), block_size=4, stride=3)
    assert len(dataset) == len(other)
    row = dataset[0]
    assert row["pixel_values"].shape == (4, 3)
    assert torch.isfinite(row["pixel_values"]).all()


def test_text_dataset_rejects_empty_packed_stream():
    with pytest.raises(ValueError):
        TextDataset(b"", block_size=4)


def test_labels_match_packed_stream():
    stream = pack_documents(["alpha", "beta"])
    dataset = TextDataset(bytes(stream), block_size=6, stride=5)
    row = dataset[0]
    flat = row["pixel_values"].reshape(-1).tolist()
    assert flat[: len(stream)] == list(stream)
    labels = row["labels"].reshape(-1).tolist()
    assert labels[: len(stream)] == list(stream)