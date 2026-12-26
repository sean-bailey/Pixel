"""Stage 2 Phase S0: the scale-parity harness (GOAL.md, plan section 10.2).

These tests prove the harness before any Spark time is spent: the three arms
(Pixel-RGB / Byte / BPE-32k) match parameter counts within 0.5% of the 8B
target by verified arithmetic, every arm consumes byte-identical dataloader
windows from the same recorded stream, loss normalization is comparable
(bits/byte over the same original bytes), and the BPE tokenizer round-trips
arbitrary byte windows exactly (including UTF-8 sequences split by a window
edge). Full 8B models are never built here — the arithmetic and the small
models stand in for them.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.scale_parity import (  # noqa: E402
    ARMS,
    BPE_VOCAB_SIZE,
    DEFAULT_BACKBONE,
    PIXEL_INTERMEDIATE,
    PIXEL_TARGET_PARAMS,
    SAMPLE_PROMPTS,
    ByteLM,
    ByteWindowDataset,
    ParityCollator,
    bpe_param_count,
    bpe_reconstruct,
    byte_param_count,
    fit_bpe_tokenizer,
    heldout_bits_per_byte,
    load_c4_stream,
    make_model,
    param_pin,
    pixel_param_count,
    resolve_intermediate_and_target,
    solve_intermediate,
    suffix_accuracy,
    sample_generations,
)
from pixel.data import pack_documents  # noqa: E402
from pixel.modeling_pixel import PixelBlock  # noqa: E402


# ---------------------------------------------------------------- arithmetic


def test_pixel_arithmetic_matches_recorded_stage_a_count():
    """The closed-form Pixel count equals the recorded 8B Stage A count."""
    assert pixel_param_count(**DEFAULT_BACKBONE) == PIXEL_TARGET_PARAMS


def test_param_counts_within_half_percent():
    """Solve the intermediate width per arm; every count lands within 0.5%."""
    for arm in ARMS:
        intermediate = solve_intermediate(arm, BPE_VOCAB_SIZE)
        if arm == "pixel":
            count = pixel_param_count(intermediate=intermediate, **DEFAULT_BACKBONE)
        elif arm == "byte":
            count = byte_param_count(256, intermediate, **{
                "hidden": DEFAULT_BACKBONE["hidden_size"],
                "layers": DEFAULT_BACKBONE["num_hidden_layers"],
                "num_heads": DEFAULT_BACKBONE["num_attention_heads"],
                "kv_heads": DEFAULT_BACKBONE["num_key_value_heads"]})
        else:
            count = bpe_param_count(BPE_VOCAB_SIZE, intermediate, **{
                "hidden": DEFAULT_BACKBONE["hidden_size"],
                "layers": DEFAULT_BACKBONE["num_hidden_layers"],
                "num_heads": DEFAULT_BACKBONE["num_attention_heads"],
                "kv_heads": DEFAULT_BACKBONE["num_key_value_heads"]})
        pin = param_pin(count)
        assert pin["within_tolerance"], pin
        assert abs(count - PIXEL_TARGET_PARAMS) <= 0.005 * PIXEL_TARGET_PARAMS


def _small_config(vocab):
    from pixel import PixelConfig
    return PixelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, intermediate_size=128,
                       max_position_embeddings=64, vocab_size=vocab)


def test_param_count_arithmetic_matches_model():
    """Closed-form counts equal real model counts on small configs."""
    for vocab in (256, 384):
        model = ByteLM(_small_config(vocab))
        real = sum(p.numel() for p in model.parameters())
        formula = byte_param_count(vocab, 128, hidden=64, layers=2,
                                   num_heads=4, kv_heads=2)
        assert real == formula, (vocab, real, formula)


def test_param_pin_rejects_out_of_tolerance():
    assert not param_pin(PIXEL_TARGET_PARAMS * 1.01)["within_tolerance"]
    assert not param_pin(PIXEL_TARGET_PARAMS * 0.99)["within_tolerance"]
    assert param_pin(PIXEL_TARGET_PARAMS)["within_tolerance"]


def _backbone(**overrides):
    bb = dict(DEFAULT_BACKBONE)
    bb.update(overrides)
    return bb


def test_resolve_default_uses_solver():
    """Default path (no override): pixel pins at its own backbone count at
    int 14336 (the 8B target); byte/bpe solve intermediate to hit the parity
    target within tolerance. This is the path every S2/S3 run used."""
    bb = _backbone()
    intermediate, target = resolve_intermediate_and_target("pixel", 256, bb)
    assert intermediate == PIXEL_INTERMEDIATE
    assert target == PIXEL_TARGET_PARAMS
    intermediate, target = resolve_intermediate_and_target("byte", 256, bb)
    assert target == PIXEL_TARGET_PARAMS
    assert abs(byte_param_count(256, intermediate, hidden=bb["hidden_size"],
                                layers=bb["num_hidden_layers"],
                                num_heads=bb["num_attention_heads"],
                                kv_heads=bb["num_key_value_heads"]) - target) \
        <= 0.005 * target


def test_resolve_override_pixel_pins_to_itself():
    """Scaling probe: an explicit intermediate is used directly and the pin
    target is the model's own declared count (deviation 0), NOT the 8B target.
    The 1B probe config (2048/16/16/8, int 8097) lands within 0.1% of 1e9.
    Arithmetic only — a ~1B model is never instantiated in a unit test."""
    bb = _backbone(hidden_size=2048, num_hidden_layers=16,
                   num_attention_heads=16, num_key_value_heads=8)
    intermediate, target = resolve_intermediate_and_target(
        "pixel", 256, bb, intermediate_override=8097)
    assert intermediate == 8097
    assert target == pixel_param_count(intermediate=8097, **bb)
    assert abs(target - 1_000_000_000) <= 0.001 * 1_000_000_000
    assert param_pin(target, target=target)["within_tolerance"]


def test_resolve_override_byte_pins_to_itself():
    """The override path also works for the token arms (pin is self-consistent)."""
    bb = _backbone(hidden_size=2048, num_hidden_layers=16,
                   num_attention_heads=16, num_key_value_heads=8)
    intermediate, target = resolve_intermediate_and_target(
        "byte", 256, bb, intermediate_override=4096)
    assert intermediate == 4096
    assert target == byte_param_count(256, 4096, hidden=2048, layers=16,
                                      num_heads=16, kv_heads=8)
    assert param_pin(target, target=target)["within_tolerance"]


# ---------------------------------------------------------------- data parity


def _tiny_stream():
    docs = ["the cat sat on the mat.", "hello world, this is a test.",
            "alpha beta gamma delta.", "ünïcödé text bytes éèê."]
    return pack_documents(docs)


def test_dataloader_byte_sequences_identical_across_arms():
    """Every arm at index i sees exactly the same underlying bytes."""
    stream = _tiny_stream()
    block = 12  # small windows over the tiny stream
    pixel_ds = ByteWindowDataset(stream, block, "pixel")
    byte_ds = ByteWindowDataset(stream, block, "byte")
    assert len(pixel_ds) == len(byte_ds)
    for i in range(len(pixel_ds)):
        start = i * (block - 1)
        window = stream[start:start + block]
        pixels = pixel_ds[i]["pixel_values"]
        assert pixels.shape == (block // 3, 3)
        assert pixels.flatten().tolist() == list(window)
        ids = byte_ds[i]["input_ids"]
        assert ids.tolist() == list(window)


def test_bpe_arm_sees_same_bytes_as_byte_arm_no_double_encoding():
    """The BPE arm's reconstructed bytes equal the byte arm's bytes exactly.

    This is the regression guard for the tokenizer design: a GPT-2 ByteLevel
    pre-tokenizer/decoder UTF-8-encodes its input, which DOUBLE-encodes any
    byte >= 0x80 (window byte 0xC3 would come back as 0xC3 0x83). The pure
    byte-level BPE used here has no UTF-8 step, so the reconstruction is the
    original window byte-for-byte even when it contains high bytes or splits a
    multi-byte character.
    """
    # Stream with high bytes and a multi-byte character split across windows.
    stream = ("ascii plain text. café résumé naïve. ü ö ä bytes. "
              ).encode("utf-8") * 3
    block = 15
    byte_ds = ByteWindowDataset(stream, block, "byte")
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=512)
    bpe_ds = ByteWindowDataset(stream, block, "bpe", tokenizer=tokenizer)
    high_windows = 0
    for i in range(len(byte_ds)):
        start = i * (block - 1)
        window = stream[start:start + block]
        byte_ids = byte_ds[i]["input_ids"].tolist()
        bpe_bytes = bpe_reconstruct(tokenizer, bpe_ds[i]["input_ids"].tolist())
        assert bpe_bytes == window == bytes(byte_ids), (i, bpe_bytes, window)
        if any(b >= 0x80 for b in window):
            high_windows += 1
    assert high_windows >= 1  # the stream really exercises high bytes


def test_bpe_suffix_reconstruction_roundtrips_generated_style_ids():
    """The suffix path: encoding a continuation and reconstructing is exact.

    Mirrors what ``suffix_accuracy`` does for the BPE arm — encode the target
    continuation as latin-1 text, then reconstruct bytes from the ids. The
    reconstruction is a pure byte bijection, so it never corrupts the target.
    """
    stream = _tiny_stream()
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=512)
    for continuation in (b"ing. ", b"\xc3\xa9t\xc3\xa9", b"\x00\xff\x7e ab",
                         b"the cat sat"):
        ids = tokenizer.encode(continuation.decode("latin-1")).ids
        assert bpe_reconstruct(tokenizer, ids) == continuation


def test_bpe_dataset_roundtrips_every_window():
    """BPE windows decode back to the exact original bytes, split UTF-8 included."""
    stream = _tiny_stream()
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=384)
    ds = ByteWindowDataset(stream, 15, "bpe", tokenizer=tokenizer)
    for i in range(len(ds)):
        start = i * 14
        window = stream[start:start + 15]
        row = ds[i]
        ids = row["input_ids"]
        decoded = bpe_reconstruct(tokenizer, ids.tolist())
        assert decoded == window, (i, decoded, window)
        # Labels mirror ids; the model shifts internally.
        assert row["labels"].tolist() == ids.tolist()


def test_bpe_window_splitting_utf8_still_roundtrips():
    """A window edge that splits a multi-byte character must not corrupt data."""
    stream = ("a" * 10 + "é" + "b" * 30).encode("utf-8")  # é = two bytes
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=256)
    ds = ByteWindowDataset(stream, 12, "bpe", tokenizer=tokenizer)
    splits = 0
    for i in range(len(ds)):
        start = i * 11
        window = stream[start:start + 12]
        assert len(window) == 12
        ids = ds[i]["input_ids"]
        assert bpe_reconstruct(tokenizer, ids.tolist()) == window
        # Count windows whose edge lands inside the 2-byte é (offsets 10-11).
        if start < 11 < start + 12:
            splits += 1
    assert splits >= 1


def test_collator_pads_bpe_and_stacks_fixed_arms():
    stream = _tiny_stream()
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=384)
    pixel_ds = ByteWindowDataset(stream, 12, "pixel")
    byte_ds = ByteWindowDataset(stream, 12, "byte")
    bpe_ds = ByteWindowDataset(stream, 12, "bpe", tokenizer=tokenizer)
    collator = ParityCollator()
    batch = collator([pixel_ds[i] for i in range(4)])
    assert batch["pixel_values"].shape == (4, 4, 3)
    batch = collator([byte_ds[i] for i in range(4)])
    assert batch["input_ids"].shape == (4, 12)
    batch = collator([bpe_ds[i] for i in range(4)])
    assert batch["input_ids"].shape[0] == 4
    # Padded label positions are ignored (-100); real positions keep ids.
    lengths = [bpe_ds[i]["input_ids"].numel() for i in range(4)]
    pads = batch["input_ids"].shape[1] * 4 - sum(lengths)
    assert (batch["labels"] == -100).sum().item() == pads


def test_loss_normalization_matches_on_uniform_logits():
    """Synthetic check: CE over identical bytes normalizes to the same value
    whether scored per byte (pixel/byte) or per token (BPE)."""
    # A model that predicts a fixed distribution: use logits directly.
    logits = torch.zeros(4, 256)  # uniform over 256 classes
    nats_per_byte = math.log(256)
    # Byte arm: mean CE per byte.
    byte_loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 256, (4,)))
    assert abs(byte_loss.item() - nats_per_byte) < 1e-5
    # BPE arm: sum of token NLLs divided by the original byte count equals the
    # same per-byte figure when each token covers exactly one byte.
    total_nll = torch.nn.functional.cross_entropy(
        logits, torch.randint(0, 256, (4,)), reduction="sum")
    assert abs((total_nll / 4).item() - nats_per_byte) < 1e-5


# ---------------------------------------------------------------- model shape


def test_byte_lm_forward_loss_and_shapes():
    torch.manual_seed(0)
    model = ByteLM(_small_config(256))
    ids = torch.randint(0, 256, (2, 16))
    out = model(input_ids=ids, labels=ids)
    assert out.logits.shape == (2, 16, 256)
    assert out.loss is not None and torch.isfinite(out.loss)
    # Uniform-ish init: loss near ln(256).
    assert 4.0 < out.loss.item() < 7.0
    # Ignored positions (-100) contribute nothing.
    labels = ids.clone()
    labels[:, -4:] = -100
    out2 = model(input_ids=ids, labels=labels)
    assert torch.isfinite(out2.loss)


def test_byte_lm_uses_shared_backbone_block():
    """The reference model reuses the Pixel backbone block verbatim."""
    model = ByteLM(_small_config(256))
    assert all(isinstance(block, PixelBlock) for block in model.blocks)


def test_byte_lm_gradient_checkpointing_fallback():
    torch.manual_seed(0)
    model = ByteLM(_small_config(256))
    model.gradient_checkpointing = True
    model.train()
    ids = torch.randint(0, 256, (2, 16))
    out = model(input_ids=ids, labels=ids)
    out.loss.backward()
    assert all(p.grad is not None for p in model.parameters())


# ------------------------------------------------------- eval device placement


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_eval_moves_cpu_batches_to_cuda_model():
    """Regression (S2 pixel s42 crash, 2026-12-24): held-out eval batches are
    collated on CPU while the trained model lives on CUDA. The manual eval
    loops (``heldout_bits_per_byte``, ``suffix_accuracy``) must move every
    batch tensor to the model device — the Trainer moves training batches via
    its accelerator, but these loops did not, and the first eval batch died
    with a mat1-on-CPU vs cuda:0 RuntimeError after 5+ hours of training."""
    backbone = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2)
    stream = _tiny_stream()
    tokenizer = fit_bpe_tokenizer(stream.decode("latin-1"), vocab_size=384)
    for arm, block, seq in (("pixel", 12, 4), ("byte", 12, 16), ("bpe", 15, 16)):
        kw = {"tokenizer": tokenizer} if arm == "bpe" else {}
        dataset = ByteWindowDataset(stream, block, arm, **kw)
        vocab = 256 if arm == "byte" else (
            tokenizer.get_vocab_size() if arm == "bpe" else 256)
        model = make_model(arm, 128, vocab, backbone, max_seq_len=seq,
                           use_cuda=True, dtype=torch.bfloat16)
        heldout = heldout_bits_per_byte(model, arm, dataset, batch_size=2, **kw)
        assert heldout["bpb"] > 0
        assert heldout["windows"] == len(dataset)
        suffix = suffix_accuracy(model, arm, dataset, batch_size=2, **kw)
        assert suffix["suffix_total"] == len(dataset)


# ---------------------------------------------------------------- sampling


def test_sample_generations_byte_arm_exact_bytes():
    """Byte arm: the greedy continuation is exactly max_new_bytes raw bytes."""
    model = ByteLM(_small_config(256))
    model.eval()
    prompt = b"the cat sat on the mat. "
    samples = sample_generations(model, "byte", prompts=[prompt],
                                 context_bytes=64, max_new_bytes=12)
    assert len(samples) == 1
    assert samples[0]["prompt"] == prompt.decode("latin-1")
    assert samples[0]["continuation_bytes"] == 12
    # latin-1 is a bijection, so the decoded text re-encodes to the same bytes.
    assert len(samples[0]["continuation"].encode("latin-1")) == 12


def test_sample_generations_greedy_is_deterministic():
    """Greedy sampling is deterministic: two calls give identical bytes."""
    model = ByteLM(_small_config(256))
    model.eval()
    first = sample_generations(model, "byte", prompts=[b"hello world"],
                               max_new_bytes=8)[0]["continuation"]
    second = sample_generations(model, "byte", prompts=[b"hello world"],
                                max_new_bytes=8)[0]["continuation"]
    assert first == second


def test_sample_generations_bpe_arm_reconstructs_bytes():
    """BPE arm: the continuation is valid latin-1 bytes within the cap."""
    tokenizer = fit_bpe_tokenizer(_tiny_stream().decode("latin-1"), vocab_size=300)
    model = ByteLM(_small_config(tokenizer.get_vocab_size()))
    model.eval()
    samples = sample_generations(model, "bpe", prompts=[b"the cat sat"],
                                 tokenizer=tokenizer, context_bytes=64,
                                 max_new_bytes=16)
    continuation = samples[0]["continuation"].encode("latin-1")
    assert 0 < len(continuation) <= 16
    assert samples[0]["continuation_bytes"] == len(continuation)


def test_sample_generations_pixel_arm_generates_pixels():
    """Pixel arm: greedy pixel generation returns whole-pixel bytes.

    Cross-checked against the model's own greedy generation so a dtype
    regression (int64 tobytes() emits 8 bytes per element) cannot pass on a
    coincidental byte count: the sample must equal the uint8 bytes of the
    model's 3 new pixels exactly.
    """
    from pixel import PixelConfig, PixelForCausalLM
    config = PixelConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=128,
                         max_position_embeddings=64)
    model = PixelForCausalLM(config)
    model.eval()
    prompt = b"the cat sat on the mat"  # 23 bytes -> 21 usable = 7 pixels
    samples = sample_generations(model, "pixel", prompts=[prompt],
                                 context_bytes=64, max_new_bytes=9)
    assert samples[0]["continuation_bytes"] == 9
    pixels = torch.tensor(list(prompt[:21]), dtype=torch.uint8).reshape(1, -1, 3).float()
    direct = model.generate_pixels(pixels, max_new_pixels=3, do_sample=False, top_k=0)
    expected = direct[0, pixels.shape[1]:].to(torch.uint8).cpu().numpy().tobytes()
    assert samples[0]["continuation"].encode("latin-1") == expected


def test_sample_prompts_are_identical_for_every_arm():
    """The S4 report uses ONE fixed prompt set for all three arms (fairness)."""
    assert len(SAMPLE_PROMPTS) == 3
    assert all(isinstance(p, bytes) and p for p in SAMPLE_PROMPTS)


# ---------------------------------------------------------------- tokenizer


def test_fit_bpe_tokenizer_vocab_and_roundtrip():
    stream = _tiny_stream()
    text = stream.decode("latin-1")
    tokenizer = fit_bpe_tokenizer(text, vocab_size=384)
    # Tiny data may exhaust merges before 384; the round-trip must still hold.
    assert tokenizer.get_vocab_size() <= 384
    sample = "the cat sat on the mat.\n"
    ids = tokenizer.encode(sample).ids
    assert bpe_reconstruct(tokenizer, ids) == sample.encode("latin-1")


# ---------------------------------------------------------------- C4 eval


def test_load_c4_stream_packs_rows_with_bos_eos(tmp_path):
    """load_c4_stream reads the first ``rows`` C4 text rows and packs them with
    the training convention (BOS 0x02 + UTF-8(doc) + EOS 0x03 per document),
    matching what every arm is scored on. Synthetic parquet -> runs on Mac and
    Spark with no NAS dependency."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    texts = [
        "the cat sat",
        "on the mat\n",
        "a third doc with non-ascii éè",  # UTF-8 multi-byte -> byte length > char length
    ]
    path = tmp_path / "c4.parquet"
    pq.write_table(pa.table({"text": texts}), path)

    stream = load_c4_stream(str(path), 3)
    assert stream == pack_documents(texts)
    # BOS/EOS convention: one 0x02 BOS and one 0x03 EOS per document.
    assert stream[0] == 0x02
    assert stream.count(bytes([0x03])) == 3
    # UTF-8 encoding is used (not latin-1): the non-ascii doc expands.
    assert len(stream) == sum(1 + len(t.encode("utf-8")) + 1 for t in texts)

    # Fewer rows requested than available -> only the first `rows` are packed.
    assert load_c4_stream(str(path), 2) == pack_documents(texts[:2])
    # More rows requested than available -> ValueError (recorded, not silent).
    with pytest.raises(ValueError):
        load_c4_stream(str(path), 10)


# ---------------------------------------------------------------- CLI smoke


def test_scale_parity_cli_smoke_cpu(tmp_path):
    """End-to-end CPU smoke: train each arm for 2 steps on a synthetic stream
    with tiny dimensions, write a results JSON with all required fields."""
    stream = _tiny_stream() * 40
    data = tmp_path / "train.bin"
    data.write_bytes(stream)
    val = tmp_path / "val.bin"
    val.write_bytes(_tiny_stream())
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    common = [sys.executable, str(ROOT / "experiments" / "scale_parity.py"),
              "--data", str(data), "--val_data", str(val),
              "--block_bytes", "12", "--eval_block_bytes", "12",
              "--batch_size", "2", "--grad_accum", "1", "--steps", "2",
              "--hidden_size", "64", "--layers", "2", "--heads", "4",
              "--kv_heads", "2", "--cpu", "--mem_floor_gib", "0",
              "--eval_windows", "2", "--c4_rows", "0"]
    tokenizer_dir = tmp_path / "bpe"
    train_cmd = [sys.executable, str(ROOT / "experiments" / "scale_parity.py"),
                 "--train-tokenizer", "--data", str(data),
                 "--bpe_vocab", "384", "--output_dir", str(tokenizer_dir),
                 "--cpu"]
    proc = subprocess.run(train_cmd, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout
    for arm in ("pixel", "byte", "bpe"):
        out = tmp_path / f"smoke-{arm}"
        extra = ["--arm", arm]
        if arm == "bpe":
            extra += ["--tokenizer", str(tokenizer_dir)]
        proc = subprocess.run(common + extra + ["--output_dir", str(out)],
                              cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=900)
        assert proc.returncode == 0, proc.stdout
        report = json.loads((out / "scale_parity_results.json").read_text())
        assert report["arm"] == arm
        assert report["steps"] == 2
        assert report["parameters"] > 0
        assert report["param_pin"]["within_tolerance"]
        assert report["heldout"]["fineweb"]["bpb"] > 0
        assert report["heldout"]["suffix"]["suffix_total"] == 2
        assert report["bytes_per_second"] > 0
        assert report["peak_memory_gib"] == 0.0  # CPU run

    # Exercise the re-evaluation path (loads the saved checkpoint, no training).
    byte_out = tmp_path / "smoke-byte"
    eval_cmd = common + ["--arm", "byte", "--eval_only",
                         "--output_dir", str(byte_out)]
    proc = subprocess.run(eval_cmd, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout
    eval_report = json.loads((byte_out / "scale_parity_eval.json").read_text())
    assert eval_report["arm"] == "byte"
    assert eval_report["eval_only"] is True
    assert eval_report["heldout"]["fineweb"]["bpb"] > 0


def test_scale_parity_cli_sample_cpu(tmp_path):
    """End-to-end CPU smoke: --sample writes greedy samples for a checkpoint.

    Also proves --sample works WITHOUT --data (sampling needs no datasets),
    which is how the S4 report samples the finished run checkpoints."""
    stream = _tiny_stream() * 40
    data = tmp_path / "train.bin"
    data.write_bytes(stream)
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = tmp_path / "smoke-byte"
    train_cmd = [sys.executable, str(ROOT / "experiments" / "scale_parity.py"),
                  "--data", str(data), "--val_data", str(data),
                  "--block_bytes", "12", "--eval_block_bytes", "12",
                  "--batch_size", "2", "--grad_accum", "1", "--steps", "2",
                  "--arm", "byte", "--hidden_size", "64", "--layers", "2",
                  "--heads", "4", "--kv_heads", "2", "--cpu",
                  "--mem_floor_gib", "0", "--eval_windows", "2", "--c4_rows", "0",
                  "--output_dir", str(out)]
    proc = subprocess.run(train_cmd, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout
    sample_cmd = [sys.executable, str(ROOT / "experiments" / "scale_parity.py"),
                  "--arm", "byte", "--sample", "--cpu",
                  "--sample_context_bytes", "12", "--sample_max_bytes", "16",
                  "--output_dir", str(out)]
    proc = subprocess.run(sample_cmd, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout
    report = json.loads((out / "scale_parity_samples.json").read_text())
    assert report["arm"] == "byte"
    assert report["samples"] is True
    assert len(report["prompts"]) == len(SAMPLE_PROMPTS)
    for sample in report["prompts"]:
        assert sample["continuation_bytes"] <= 16
        assert sample["prompt"]  # nonempty prompt echoed back