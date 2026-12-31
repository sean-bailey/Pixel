"""Stage 2 Phase S0: the scale-parity harness (GOAL.md; plan section 10.2).

Trains three 8B arms on the SAME recorded byte stream and measures which
factorization — Pixel-RGB, Byte (256-way), or BPE-32k — holds its own under
matched steps AND matched wall clock. A negative verdict is a success.

Design decisions (all recorded here so the runs are reproducible):

- Arms share one backbone family: hidden 4096, 32 layers, 32 heads, 8 KV
  heads, RoPE/RMSNorm/SwiGLU/GQA/causal-SDPA. The Byte/BPE arms reuse
  ``PixelBlock`` verbatim; only embeddings/head and the input factorization
  differ. ``intermediate_size`` is solved per arm so every arm's parameter
  count lands within 0.5% of the Pixel target 6,984,848,128 (verified
  arithmetically by ``solve_intermediate`` + tests).
- Data parity: every arm consumes byte-identical windows of the recorded
  FineWeb-Edu subset (``~/pixel-data/10BT-f8-d200000-s42-train.bin``).
  A window is ``block_bytes`` consecutive bytes (default 3072 = 1024 pixels,
  the Stage A block size) with a 1-byte overlap stride. Dataset length is
  computed from the byte stream alone, so all arms have identical lengths and
  the HF seeded sampler yields identical window indices for every arm.
- BPE: pure byte-level BPE (32k vocab) trained on the recorded subset ONLY.
  The stream is decoded latin-1 (a bijection between bytes and characters)
  and tokenized with a BPE model that has NO pre-tokenizer and NO decoder, so
  there is no UTF-8 step anywhere: the GPT-2 ByteLevel pair would
  double-encode bytes >= 0x80 and the BPE arm would not see the same bytes as
  the other arms. Here windows that split UTF-8 sequences round-trip exactly
  and the BPE arm sees the same bytes byte for byte. Bytes are recovered with
  ``bpe_reconstruct`` (concatenate token characters, latin-1-encode). Loss is
  normalized per ORIGINAL byte, never per token.
- Held-out metrics, identical for every arm: bits/byte on >= 512 FineWeb-Edu
  validation windows (the recorded val split is 0.97 MB, so eval windows are
  1536 bytes = 512 pixels -> 629 windows), greedy six-byte suffix accuracy on
  the same windows, and bits/byte on C4 validation using the first
  ``--c4_rows`` parquet rows (recorded indices, packed with the same
  BOS/EOS convention as training).
- Training stack: bf16 on CUDA, 8-bit AdamW (bitsandbytes), lr 3e-4,
  wd 0.01, cosine + 100-step warmup, gradient checkpointing, memory watchdog.
  Reuses ``pixel.trainer``.

Commands (run from ~/Pixel on the Spark with PYTHONPATH=.):

    # 1. Train the BPE tokenizer on the recorded subset (once):
    ~/pixel-venv/bin/python experiments/scale_parity.py \
        --train-tokenizer --data ~/pixel-data/10BT-f8-d200000-s42-train.bin \
        --bpe_vocab 32000 --output_dir ~/pixel-data/bpe-32k

    # 2. One parity run (calibrate with --steps 200):
    ~/pixel-venv/bin/python experiments/scale_parity.py \
        --arm byte --seed 42 --steps 2000 \
        --data ~/pixel-data/10BT-f8-d200000-s42-train.bin \
        --val_data ~/pixel-data/10BT-f8-d200000-s42-val.bin \
        --tokenizer ~/pixel-data/bpe-32k \
        --output_dir ~/pixel-runs/scale-parity/byte-s42

    # 3. Re-evaluate a finished checkpoint without training:
    ... --arm pixel --eval_only --no_eval ...
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from torch.utils.data import Dataset
from transformers import set_seed

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, register_auto_classes
from pixel.modeling_pixel import (
    CausalLMOutput,
    PixelBlock,
    PixelPreTrainedModel,
    RMSNorm,
    rotary_embedding,
)
from pixel.trainer import install_memory_watchdog, resolve_precision, training_args

ARMS = ("pixel", "byte", "bpe")
PIXEL_TARGET_PARAMS = 6_984_848_128  # verified Stage A count (plan §9.2)
BPE_VOCAB_SIZE = 32_000
DEFAULT_BLOCK_BYTES = 3072        # = 1024 pixels, the Stage A block size
DEFAULT_EVAL_BLOCK_BYTES = 1536   # = 512 pixels; 629 windows over the 0.97 MB val split
DEFAULT_C4_ROWS = 1024
# Fixed S4 report prompts: ONE set, identical for every arm, greedy
# continuation (plan §10.2). Chosen to span expository web text, a
# structured recipe, and code — the recorded corpus covers all three.
SAMPLE_PROMPTS = [
    b"The theory of evolution by natural selection states that ",
    b"The following is a recipe for chocolate chip cookies:\n\nIngredients",
    b"def fibonacci(n):\n    ",
]
# Backbone shared by all arms (plan §9.1 GOAL config).
DEFAULT_BACKBONE = dict(hidden_size=4096, num_hidden_layers=32,
                        num_attention_heads=32, num_key_value_heads=8)
PIXEL_INTERMEDIATE = 14336
PARAM_TOLERANCE = 0.005  # ±0.5%


# --------------------------------------------------------------- arithmetic


def byte_param_count(vocab, intermediate, hidden=4096, layers=32,
                     num_heads=32, kv_heads=8):
    """Closed-form trainable count for the ByteLM reference arm.

    Token embedding + per-block (two norms, QKV, output, SwiGLU) + final
    norm + untied LM head (no bias). Mirrors ``ByteLM.__init__`` exactly;
    the test suite pins the two together on a small config.
    """
    head_dim = hidden // num_heads
    kv_dim = kv_heads * head_dim
    per_block = 2 * hidden + hidden * (hidden + 2 * kv_dim) + hidden * hidden \
        + 3 * hidden * intermediate
    return 2 * vocab * hidden + layers * per_block + hidden


def bpe_param_count(vocab, intermediate, **kwargs):
    """Same backbone as the byte arm; only the vocabulary differs."""
    return byte_param_count(vocab, intermediate, **kwargs)


def pixel_param_count(intermediate=PIXEL_INTERMEDIATE, channels=3, **backbone):
    """Closed-form count for the Pixel arm (delegates to the config).

    ``channels`` is the group size G (Stage 3): the count is the G-form of
    plan §4.1, so each pixel-G arm pins against its OWN declared count.
    """
    return PixelConfig.param_count(PixelConfig(intermediate_size=intermediate,
                                               channels=channels, **backbone))


def solve_intermediate(arm, bpe_vocab, backbone=None,
                       target=PIXEL_TARGET_PARAMS):
    """Intermediate width for one arm, within tolerance of ``target``.

    ``target`` defaults to the recorded 8B Pixel count; the test suite and
    downscale runs pass the Pixel count of their own backbone instead.
    """
    backbone = backbone or DEFAULT_BACKBONE
    if arm == "pixel":
        count = pixel_param_count(**backbone)
        if abs(count - target) > PARAM_TOLERANCE * target:
            raise ValueError(f"pixel arm count {count:,} off target {target:,}")
        return PIXEL_INTERMEDIATE
    vocab = 256 if arm == "byte" else bpe_vocab
    dims = dict(hidden=backbone["hidden_size"], layers=backbone["num_hidden_layers"],
                num_heads=backbone["num_attention_heads"],
                kv_heads=backbone["num_key_value_heads"])
    per_layer = byte_param_count(vocab, 2, **dims) - byte_param_count(vocab, 1, **dims)
    at_one = byte_param_count(vocab, 1, **dims)
    if target <= at_one:
        raise ValueError("target smaller than the minimal reference model")
    # The count is affine in the intermediate width: solve, pick the nearer
    # integer, then verify the pin.
    estimate = (target - at_one) / per_layer
    best = min((math.floor(estimate), math.ceil(estimate)),
               key=lambda w: abs(byte_param_count(vocab, w, **dims) - target))
    count = byte_param_count(vocab, best, **dims)
    if abs(count - target) > PARAM_TOLERANCE * target:
        raise ValueError(f"{arm} arm cannot match {target:,} within "
                         f"{PARAM_TOLERANCE:.1%} (best {count:,})")
    return best


def resolve_intermediate_and_target(arm, vocab, backbone,
                                    intermediate_override=None, group_size=3):
    """Resolve ``(intermediate, pin target)`` for one arm.

    Default path (``intermediate_override is None``): the parity target is the
    Pixel count of the backbone and ``solve_intermediate`` picks the arm's
    intermediate width to land within tolerance of it — this is the path every
    S2/S3 parity run used (all three arms pinned to the 8B target).

    Override path (the optional scaling probe): use the explicit intermediate
    directly and pin the model against its OWN declared count (deviation 0),
    not the 8B parity target — the probe pins each size to itself, since a 1B
    or 3.44B model is not supposed to match the 8B count. For pixel arms
    ``group_size`` selects which G-form count the override pins against
    (Stage-3 G sweep: one intermediate across all G arms, each arm pinned to
    its own declared count). Arithmetic only; no model is instantiated here.
    """
    if intermediate_override is not None:
        intermediate = int(intermediate_override)
        if arm == "pixel":
            target = pixel_param_count(intermediate=intermediate,
                                       channels=group_size, **backbone)
        else:
            target = byte_param_count(vocab, intermediate,
                                      hidden=backbone["hidden_size"],
                                      layers=backbone["num_hidden_layers"],
                                      num_heads=backbone["num_attention_heads"],
                                      kv_heads=backbone["num_key_value_heads"])
        return intermediate, target
    target = pixel_param_count(**backbone)
    intermediate = solve_intermediate(arm, vocab, backbone, target=target)
    return intermediate, target


def param_pin(count, target=PIXEL_TARGET_PARAMS):
    """Report the parameter pin for a count: deviation and tolerance verdict."""
    deviation = (count - target) / target
    return {"count": count, "target": target, "deviation": deviation,
            "tolerance": PARAM_TOLERANCE,
            "within_tolerance": abs(deviation) <= PARAM_TOLERANCE}


# -------------------------------------------------------------------- model


class ByteLM(PixelPreTrainedModel):
    """Token-level reference arm: learned embeddings + untied head.

    The backbone blocks are the SAME ``PixelBlock`` modules the Pixel arm
    uses (RoPE, RMSNorm, SwiGLU, grouped-query causal SDPA), so the
    comparison isolates the input factorization, not the architecture.
    Loss is the mean NLL per scored token (per byte for the byte arm,
    per token for BPE — the metrics normalize by original bytes).
    """

    config_class = PixelConfig
    base_model_prefix = "byte"
    main_input_name = "input_ids"

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        self.token_embedding = nn.Embedding(config.vocab_size, h)
        self.blocks = nn.ModuleList(PixelBlock(config)
                                    for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(h, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(h, config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.post_init()

    def _encode(self, input_ids):
        # Embedding indices stay long; the output takes the weight dtype.
        x = self.token_embedding(input_ids)
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        cos, sin = rotary_embedding(x.shape[1], head_dim, self.config.rope_theta,
                                    x.device, x.dtype)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                # transformers >= 5 only installs _gradient_checkpointing_func
                # via gradient_checkpointing_enable(); fall back to torch's.
                fn = getattr(self, "_gradient_checkpointing_func", None)
                if fn is None:
                    from torch.utils.checkpoint import checkpoint as fn
                x = fn(block.__call__, x, cos, sin)
            else:
                x = block(x, cos, sin)
        return self.norm(x)

    def forward(self, input_ids=None, labels=None, **kwargs):
        """Logits at position t predict token t+1; -100 labels are ignored."""
        hidden = self._encode(input_ids)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            if not isinstance(labels, torch.Tensor) or labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            targets = labels[:, 1:].long()
            nll = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                                  targets.reshape(-1), ignore_index=-100,
                                  reduction="sum")
            loss = nll / (targets != -100).sum().clamp_min(1)
        return CausalLMOutput(loss=loss, logits=logits)


def make_model(arm, intermediate, vocab, backbone, max_seq_len, use_cuda, dtype,
               group_size=3):
    """Instantiate one arm on the target device/dtype without CPU spikes."""
    config = PixelConfig(intermediate_size=intermediate,
                         max_position_embeddings=max_seq_len, **backbone)
    if arm == "pixel":
        config.channels = group_size  # Stage 3: G-aware pixel factorization
    else:
        config.vocab_size = vocab
    if use_cuda:
        old = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device("cuda"):
                model = PixelForCausalLM(config) if arm == "pixel" else ByteLM(config)
        finally:
            torch.set_default_dtype(old)
    else:
        model = PixelForCausalLM(config) if arm == "pixel" else ByteLM(config)
    return model


# -------------------------------------------------------------------- data


class ByteWindowDataset(Dataset):
    """Byte-identical windows over one packed stream, viewed per arm.

    Window ``i`` covers bytes ``[i*(block-1), i*(block-1) + block)``. The
    length depends only on the stream and block size, so every arm has the
    same length and the HF seeded sampler yields the same indices everywhere.
    Pixel arms pack each window as ``view(-1, group_size)`` (Stage 3: G is a
    harness parameter; ``block_bytes % group_size == 0`` is enforced).
    """

    def __init__(self, stream, block_bytes, arm, tokenizer=None, group_size=3):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if arm == "pixel" and block_bytes % group_size:
            raise ValueError(f"pixel windows must contain whole {group_size}-byte "
                             f"groups (block_bytes {block_bytes} is not divisible "
                             f"by group_size {group_size})")
        if block_bytes < 4:
            raise ValueError("block_bytes must be >= 4")
        if arm == "bpe" and tokenizer is None:
            raise ValueError("the BPE arm needs a tokenizer")
        self.arm = arm
        self.block_bytes = block_bytes
        self.group_size = group_size
        self.stride = block_bytes - 1
        if not stream:
            raise ValueError("empty stream")
        self.data = torch.frombuffer(bytearray(stream), dtype=torch.uint8)
        self.count = 1 + (len(stream) - block_bytes) // self.stride
        if self.count < 1:
            raise ValueError("stream shorter than one window")
        self.tokenizer = tokenizer

    def __len__(self):
        return self.count

    def window_bytes(self, index):
        """The raw bytes of one window (needed for exact BPE suffix checks)."""
        start = index * self.stride
        return self.data[start:start + self.block_bytes].numpy().tobytes()

    def __getitem__(self, index):
        if index < 0 or index >= self.count:
            raise IndexError(index)
        start = index * self.stride
        chunk = self.data[start:start + self.block_bytes]
        if self.arm == "pixel":
            pixels = chunk.view(-1, self.group_size).float()
            return {"pixel_values": pixels,
                    "labels": chunk.view(-1, self.group_size).long()}
        if self.arm == "byte":
            ids = chunk.long()
            return {"input_ids": ids, "labels": ids.clone()}
        # BPE: latin-1 is a bijection bytes<->characters, so windows that
        # split UTF-8 sequences still round-trip exactly.
        text = chunk.numpy().tobytes().decode("latin-1")
        ids = torch.tensor(self.tokenizer.encode(text).ids, dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


class ParityCollator:
    """Stack fixed-shape arms; right-pad token arms (labels -100 on pads).

    Right-padding is safe for causal training: real positions never attend
    to later pad positions, and pad outputs are masked out of the loss.
    """

    def __call__(self, rows):
        if not rows:
            raise ValueError("Cannot collate an empty batch")
        keys = rows[0].keys()
        if "pixel_values" in keys:
            return {key: torch.stack([row[key] for row in rows]) for key in keys}
        max_len = max(row["input_ids"].numel() for row in rows)
        input_ids = torch.zeros((len(rows), max_len), dtype=torch.long)
        labels = torch.full((len(rows), max_len), -100, dtype=torch.long)
        for i, row in enumerate(rows):
            n = row["input_ids"].numel()
            input_ids[i, :n] = row["input_ids"]
            labels[i, :n] = row["labels"]
        return {"input_ids": input_ids, "labels": labels}


def fit_bpe_tokenizer(text, vocab_size=BPE_VOCAB_SIZE):
    """Pure byte-level BPE over the latin-1 decoded stream.

    Design (recorded so the runs are reproducible): a ``models.BPE()`` with
    NO pre-tokenizer and NO decoder, trained on the latin-1 decoded stream.
    Latin-1 is a bijection between bytes and the characters U+0000..U+00FF,
    so the model operates directly on byte values — one character per byte —
    with no UTF-8 step anywhere. This matters: the GPT-2 ByteLevel
    pre-tokenizer/decoder pair UTF-8-encodes its input, which DOUBLE-encodes
    any byte >= 0x80 (a window byte 0xC3 becomes the two bytes 0xC3 0x83), so
    the BPE arm would not see the same bytes as the other arms. Here it does,
    byte for byte, and windows that split UTF-8 sequences round-trip exactly.

    Byte recovery is explicit (``bpe_reconstruct``): concatenate each token's
    characters and latin-1-encode. There is no decoder UTF-8 step, so an
    arbitrary generated token sequence maps back to bytes without corruption.

    The full latin-1 alphabet is prepended so every byte-level symbol any
    window can produce is in the vocabulary: a window holding a byte that
    never occurred in training would otherwise be silently dropped.
    """
    from tokenizers import Tokenizer, models, trainers

    tokenizer = Tokenizer(models.BPE())
    alphabet = "".join(chr(b) for b in range(256))
    tokenizer.train_from_iterator([alphabet + text], trainers.BpeTrainer(
        vocab_size=vocab_size, show_progress=False))
    return tokenizer


def bpe_reconstruct(tokenizer, ids):
    """The original bytes a token-id sequence represents.

    Each id maps to its token string; the string's characters are latin-1
    (one character == one byte), so concatenating and latin-1-encoding
    recovers the exact bytes. This is a pure bijection with no UTF-8 step, so
    it is exact for any sequence the model could generate.
    """
    inverse = {v: k for k, v in tokenizer.get_vocab().items()}
    return "".join(inverse[t] for t in ids).encode("latin-1")


def load_c4_stream(parquet_path, rows):
    """Pack the first ``rows`` C4 validation rows with the training convention."""
    import pyarrow.parquet as pq

    from pixel.data import pack_documents

    parquet = pq.ParquetFile(parquet_path)
    texts = []
    for batch in parquet.iter_batches(batch_size=rows, columns=["text"]):
        texts.extend(t for t in batch.column("text").to_pylist() if t)
        if len(texts) >= rows:
            break
    if len(texts) < rows:
        raise ValueError(f"C4 parquet has fewer than {rows} rows")
    return pack_documents(texts[:rows])


# ----------------------------------------------------------------- metrics


def _model_device(model):
    """Device holding the model's parameters.

    Eval batches are collated on CPU; the Trainer moves training batches via
    its accelerator, but the manual held-out loops must move them themselves.
    (S2 pixel s42 crashed at the first eval batch with mat1-on-CPU vs
    cuda:0 weights after 5+ hours of training — this helper is the fix.)
    """
    device = getattr(model, "device", None)
    return device if device is not None else next(model.parameters()).device


@torch.no_grad()
def heldout_bits_per_byte(model, arm, dataset, tokenizer=None, batch_size=4,
                          max_windows=None):
    """Bits per byte over held-out windows (batched, identical per arm).

    Each arm is scored on its native shift convention: Pixel scores every
    byte after the first group (G bytes per position, Stage 3), Byte every
    byte after the first, BPE every byte covered by tokens after the first.
    The scored-byte count is exact per arm and recorded, so the
    normalization is honest.
    """
    model.eval()
    device = _model_device(model)
    collator = ParityCollator()
    inverse = ({v: k for k, v in tokenizer.get_vocab().items()}
               if arm == "bpe" else None)
    total_nll = 0.0
    total_bytes = 0
    seen = 0
    count = len(dataset) if max_windows is None else min(max_windows, len(dataset))
    for start in range(0, count, batch_size):
        rows = [dataset[i] for i in range(start, min(start + batch_size, count))]
        batch = {k: v.to(device) for k, v in collator(rows).items()}
        if arm == "pixel":
            outputs = model(pixel_values=batch["pixel_values"], labels=batch["labels"])
            scored = (batch["labels"].shape[1] - 1) * dataset.group_size * len(rows)
            total_nll += outputs.loss.item() * scored
        else:
            outputs = model(input_ids=batch["input_ids"], labels=batch["labels"])
            targets = batch["labels"][:, 1:]
            logits = outputs.logits[:, :-1].reshape(-1, outputs.logits.shape[-1]).float()
            total_nll += F.cross_entropy(logits, targets.reshape(-1),
                                         ignore_index=-100, reduction="sum").item()
            if arm == "byte":
                scored = (targets != -100).sum().item()
            else:
                # Bytes covered by scored tokens: every window is exactly
                # block_bytes bytes and its tokens cover all of them, so the
                # scored bytes are the window minus the bytes of its first
                # token (context only, never scored). numel() would count
                # tokens, not bytes.
                scored = 0
                for row in rows:
                    first_id = row["input_ids"][0].item()
                    first_span = len(inverse[first_id].encode("latin-1"))
                    scored += dataset.block_bytes - first_span
        total_bytes += scored
        seen += len(rows)
    return {"bpb": total_nll / max(total_bytes, 1) / math.log(2),
            "windows": seen, "scored_bytes": total_bytes}


@torch.no_grad()
def suffix_accuracy(model, arm, dataset, tokenizer=None, batch_size=8,
                    max_windows=None):
    """Greedy six-byte suffix recovery on held-out windows.

    Pixel: condition on all but the last ceil(6/G) pixels, generate ceil(6/G)
    pixels, decode, and compare the FIRST six bytes (G=3 reduces exactly to
    the historical two-pixel rule). Byte: condition on all but the last six
    bytes, generate six.
    BPE: condition on the tokens of all but the last six bytes, generate
    eight tokens (each >= 1 byte, so >= 8 bytes), reconstruct the generated
    bytes with ``bpe_reconstruct`` and compare the first six. BPE contexts are
    variable-length, so this arm generates per window (batching would read pad
    positions, not context ends). Reconstruction is a pure byte bijection with
    no UTF-8 step, so a generated continuation is compared byte-for-byte and a
    correct prediction is never rejected.
    """
    model.eval()
    device = _model_device(model)
    correct = 0
    total = 0
    count = len(dataset) if max_windows is None else min(max_windows, len(dataset))
    inverse = ({v: k for k, v in tokenizer.get_vocab().items()}
               if arm == "bpe" else None)
    for start in range(0, count, batch_size):
        indices = list(range(start, min(start + batch_size, count)))
        rows = [dataset[i] for i in indices]
        if arm == "pixel":
            # Stage 3: G-aware suffix rule. At G > 3 one generated pixel can
            # carry more than six bytes; only the first six decoded bytes are
            # compared, so a correct six-byte suffix is never rejected.
            n_pixels = -(-6 // dataset.group_size)
            pixels = torch.stack([r["pixel_values"][:-n_pixels] for r in rows]).to(device)
            targets = torch.stack([r["pixel_values"][-n_pixels:] for r in rows]).to(device)
            generated = model.generate_pixels(pixels, max_new_pixels=n_pixels,
                                              do_sample=False, top_k=0)
            gen_bytes = generated.to(torch.uint8).flatten(1)[:, :6]
            target_bytes = targets.to(torch.uint8).flatten(1)[:, :6]
            correct += int((gen_bytes == target_bytes).all(1).sum())
        elif arm == "byte":
            context = torch.stack([r["input_ids"][:-6] for r in rows]).to(device)
            targets = torch.stack([r["input_ids"][-6:] for r in rows]).to(device)
            generated = context
            for _ in range(6):
                prediction = model(input_ids=generated).logits[:, -1].argmax(-1, keepdim=True)
                generated = torch.cat((generated, prediction), dim=1)
            correct += int((generated[:, -6:] == targets).all(1).sum())
        else:
            for i in indices:
                window = dataset.window_bytes(i)
                target = window[-6:]
                context_ids = tokenizer.encode(window[:-6].decode("latin-1")).ids
                gen = list(context_ids)
                for _ in range(8):
                    batched = torch.tensor([gen], dtype=torch.long).to(device)
                    prediction = model(input_ids=batched).logits[:, -1].argmax(-1).item()
                    gen.append(prediction)
                continuation = "".join(inverse[t] for t in gen[len(context_ids):])
                correct += int(continuation.encode("latin-1")[:6] == target)
        total += len(rows)
    return {"suffix_correct": correct, "suffix_total": total,
            "suffix_accuracy": correct / max(total, 1)}


@torch.no_grad()
def sample_generations(model, arm, prompts=None, tokenizer=None,
                       context_bytes=384, max_new_bytes=96):
    """Greedy continuations for fixed prompts — the S4 report samples.

    Identical prompts for every arm; each arm generates in its native
    factorization and the output is converted back to bytes:

    - pixel: condition on whole pixels (a trailing partial pixel is dropped
      to keep the grid aligned, matching training), generate
      ``ceil(max_new_bytes / G)`` pixels greedily (``do_sample=False``),
      take the first ``max_new_bytes`` bytes.
    - byte: greedy loop over raw byte ids (256-way head), ``max_new_bytes``
      steps, exact byte count.
    - bpe: greedy token loop; bytes are recovered with ``bpe_reconstruct``
      and truncated at ``max_new_bytes``. A step cap of ``4 * max_new_bytes``
      guards the degenerate single-token repetition loops observed in the S2
      BPE suffix diagnostic (the cap truncates, it never fabricates bytes).
    """
    prompts = SAMPLE_PROMPTS if prompts is None else prompts
    device = _model_device(model)
    model.eval()
    samples = []
    for prompt in prompts:
        prompt = bytes(prompt)
        context = prompt[-context_bytes:]
        if arm == "pixel":
            g = model.config.channels
            usable = len(context) - len(context) % g
            pixels = torch.tensor(list(context[:usable]), dtype=torch.uint8
                                  ).reshape(1, -1, g).float()
            generated = model.generate_pixels(
                pixels, max_new_pixels=-(-max_new_bytes // g),
                do_sample=False, top_k=0)
            new_pixels = generated[0, pixels.shape[1]:]
            # uint8, NOT long: int64 tobytes() emits 8 bytes per element.
            continuation = new_pixels.to(torch.uint8).cpu().numpy().tobytes()[:max_new_bytes]
        elif arm == "byte":
            ids = torch.tensor(list(context), dtype=torch.long).unsqueeze(0).to(device)
            generated = ids
            for _ in range(max_new_bytes):
                prediction = model(input_ids=generated).logits[:, -1].argmax(-1, keepdim=True)
                generated = torch.cat((generated, prediction), dim=1)
            # uint8, NOT long: int64 tobytes() emits 8 bytes per element.
            continuation = generated[0, len(context):].to(torch.uint8).cpu().numpy().tobytes()
        else:
            context_ids = tokenizer.encode(context.decode("latin-1")).ids
            gen = list(context_ids)
            continuation = b""
            for _ in range(4 * max_new_bytes):
                batched = torch.tensor([gen], dtype=torch.long).to(device)
                prediction = model(input_ids=batched).logits[:, -1].argmax(-1).item()
                gen.append(prediction)
                continuation = bpe_reconstruct(tokenizer, gen[len(context_ids):])
                if len(continuation) >= max_new_bytes:
                    break
            continuation = continuation[:max_new_bytes]
        samples.append({
            "prompt": prompt.decode("latin-1"),
            "continuation": continuation.decode("latin-1"),
            "continuation_bytes": len(continuation),
        })
    return samples


# --------------------------------------------------------------- trajectory


class TrajectoryEvalCallback(transformers.TrainerCallback):
    """Mid-training held-out eval (Stage-3 Q2 catch-up trajectories).

    Every ``every`` optimizer steps, score the first ``max_windows`` windows
    of the held-out dataset and APPEND ``{step, bpb, scored_bytes}`` to
    ``path`` (trajectory.jsonl). The file is an audit trail: never truncated,
    safe to resume into. The eval subset is the head of the held-out stream —
    byte-identical across arms — so trajectory points are comparable between
    arms. Training mode is restored after each score.
    """

    def __init__(self, every, model, arm, dataset, path, tokenizer=None,
                 batch_size=1, max_windows=256):
        self.every = int(every)
        self.model = model
        self.arm = arm
        self.dataset = dataset
        self.path = Path(path)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_windows = max_windows

    def on_step_end(self, args, state, control, **kwargs):
        if self.every <= 0 or state.global_step % self.every:
            return
        was_training = self.model.training
        result = heldout_bits_per_byte(
            self.model, self.arm, self.dataset, tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            max_windows=min(self.max_windows, len(self.dataset)))
        if was_training:
            self.model.train()
        record = {"step": int(state.global_step), "bpb": result["bpb"],
                  "scored_bytes": result["scored_bytes"]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"trajectory step={record['step']} bpb={record['bpb']:.6f} "
              f"scored_bytes={record['scored_bytes']}", flush=True)


# ------------------------------------------------------------------- runs


def build_datasets(args, tokenizer):
    if not args.val_data and not args.no_eval:
        raise SystemExit("--val_data is required unless --no_eval")
    train_stream = Path(args.data).expanduser().read_bytes()
    train = ByteWindowDataset(train_stream, args.block_bytes, args.arm, tokenizer,
                              group_size=args.group_size)
    val = None
    c4 = None
    if not args.no_eval:
        val_stream = Path(args.val_data).expanduser().read_bytes()
        val = ByteWindowDataset(val_stream, args.eval_block_bytes, args.arm, tokenizer,
                                group_size=args.group_size)
        if args.c4_rows and args.c4_path:
            stream = load_c4_stream(args.c4_path, args.c4_rows)
            c4 = ByteWindowDataset(stream, args.eval_block_bytes, args.arm, tokenizer,
                                   group_size=args.group_size)
    return train, val, c4


def evaluate(model, args, arm, val, c4, tokenizer):
    """The shared held-out metric suite, identical for every arm."""
    heldout = {}
    if val is not None:
        if arm == "bpe":
            heldout["fineweb"] = heldout_bits_per_byte(
                model, arm, val, tokenizer=tokenizer, max_windows=args.eval_windows)
        else:
            heldout["fineweb"] = heldout_bits_per_byte(
                model, arm, val, max_windows=args.eval_windows)
        heldout["suffix"] = suffix_accuracy(model, arm, val, tokenizer=tokenizer,
                                            max_windows=args.eval_windows)
    if c4 is not None:
        if arm == "bpe":
            heldout["c4"] = heldout_bits_per_byte(
                model, arm, c4, tokenizer=tokenizer, max_windows=args.eval_windows)
        else:
            heldout["c4"] = heldout_bits_per_byte(
                model, arm, c4, max_windows=args.eval_windows)
    return heldout


def train_arm(args, backbone):
    """Train one arm end-to-end and write the results JSON."""
    register_auto_classes()
    install_memory_watchdog(floor_gib=args.mem_floor_gib)
    set_seed(args.seed)

    tokenizer = None
    if args.arm == "bpe":
        if not args.tokenizer:
            raise SystemExit("the BPE arm needs --tokenizer (train it with "
                             "--train-tokenizer first)")
        from tokenizers import Tokenizer
        tok_path = Path(args.tokenizer).expanduser()
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path))

    train, val, c4 = build_datasets(args, tokenizer)
    print(f"arm={args.arm} seed={args.seed} train windows={len(train)} "
          f"val windows={len(val) if val else 0} "
          f"c4 windows={len(c4) if c4 else 0}", flush=True)

    vocab = 256 if args.arm == "byte" else (
        tokenizer.get_vocab_size() if tokenizer else BPE_VOCAB_SIZE)
    intermediate, target = resolve_intermediate_and_target(
        args.arm, vocab, backbone, intermediate_override=args.intermediate,
        group_size=args.group_size)
    max_seq_len = (args.block_bytes // args.group_size if args.arm == "pixel"
                   else args.block_bytes)
    use_cuda = not args.cpu and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    model = make_model(args.arm, intermediate, vocab, backbone, max_seq_len,
                       use_cuda, dtype, group_size=args.group_size)
    count = sum(p.numel() for p in model.parameters())
    pin = param_pin(count, target=target)
    print(f"intermediate={intermediate} params={count:,} pin={pin}", flush=True)
    if not pin["within_tolerance"]:
        raise SystemExit(f"parameter pin violated: {pin}")

    precision = resolve_precision(use_cuda)
    kwargs = dict(
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        max_steps=args.steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=max(args.steps // 4, 1),
        save_total_limit=2,
        logging_steps=10,
        seed=args.seed,
        use_cpu=args.cpu,
        dataloader_pin_memory=use_cuda,
        gradient_checkpointing=True,
        report_to="none",
        **precision,
    )
    if args.optimizer == "adamw_bnb_8bit" and use_cuda:
        kwargs["optim"] = "adamw_bnb_8bit"
    args_train = training_args(str(Path(args.output_dir).expanduser()), **kwargs)
    trainer = PixelTrainer(model=model, args=args_train, train_dataset=train,
                           data_collator=ParityCollator())
    trajectory_path = None
    if args.eval_every > 0 and val is not None:
        trajectory_path = Path(args.output_dir).expanduser() / "trajectory.jsonl"
        trainer.add_callback(TrajectoryEvalCallback(
            every=args.eval_every, model=model, arm=args.arm, dataset=val,
            path=trajectory_path, tokenizer=tokenizer, batch_size=args.batch_size))
    t0 = time.perf_counter()
    trainer.train(resume_from_checkpoint=args.resume)
    elapsed = time.perf_counter() - t0
    out = Path(args.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))

    bytes_per_step = args.batch_size * args.grad_accum * args.block_bytes
    seconds_per_step = elapsed / max(trainer.state.global_step, 1)
    peak_gib = (torch.cuda.max_memory_allocated() / 2**30) if use_cuda else 0.0

    heldout = evaluate(model, args, args.arm, val, c4, tokenizer) \
        if not args.no_eval else {}

    report = {
        "arm": args.arm, "seed": args.seed, "steps": args.steps,
        "group_size": args.group_size,
        "parameters": count, "param_pin": pin,
        "intermediate_size": intermediate, "vocab_size": vocab,
        "block_bytes": args.block_bytes, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "bytes_per_step": bytes_per_step,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps, "optimizer": args.optimizer,
        "elapsed_seconds": elapsed, "seconds_per_step": seconds_per_step,
        "bytes_per_second": bytes_per_step / max(seconds_per_step, 1e-9),
        "peak_memory_gib": peak_gib,
        "heldout": heldout,
        "trajectory": str(trajectory_path) if trajectory_path else None,
        "device": "cuda" if use_cuda else "cpu",
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "output_dir": str(out),
    }
    (out / "scale_parity_results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("arm", "seed", "steps", "parameters", "seconds_per_step",
                       "bytes_per_second", "peak_memory_gib")}), flush=True)
    return report


def eval_checkpoint(args, backbone):
    """Load a finished checkpoint and run the shared metric suite (no training)."""
    register_auto_classes()
    out = Path(args.output_dir).expanduser()
    tokenizer = None
    if args.arm == "bpe":
        from tokenizers import Tokenizer
        tok_path = Path(args.tokenizer).expanduser()
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path))
    use_cuda = not args.cpu and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if args.arm == "pixel":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(out), dtype=dtype)
    else:
        model = ByteLM.from_pretrained(str(out), dtype=dtype)
    if use_cuda:
        model = model.to("cuda")
    _, val, c4 = build_datasets(args, tokenizer)
    heldout = evaluate(model, args, args.arm, val, c4, tokenizer)
    report = {"arm": args.arm, "eval_only": True, "heldout": heldout,
              "output_dir": str(out)}
    (out / "scale_parity_eval.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


def sample_checkpoint(args, backbone):
    """Load a finished checkpoint and write greedy report samples (S4).

    Needs no datasets (unlike --eval_only): the prompts are fixed constants,
    so --data is not required here.
    """
    register_auto_classes()
    out = Path(args.output_dir).expanduser()
    tokenizer = None
    if args.arm == "bpe":
        from tokenizers import Tokenizer
        tok_path = Path(args.tokenizer).expanduser()
        if tok_path.is_dir():
            tok_path = tok_path / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tok_path))
    use_cuda = not args.cpu and torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if args.arm == "pixel":
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(out), dtype=dtype)
    else:
        model = ByteLM.from_pretrained(str(out), dtype=dtype)
    if use_cuda:
        model = model.to("cuda")
    samples = sample_generations(model, args.arm, tokenizer=tokenizer,
                                 context_bytes=args.sample_context_bytes,
                                 max_new_bytes=args.sample_max_bytes)
    report = {"arm": args.arm, "samples": True,
              "context_bytes": args.sample_context_bytes,
              "max_new_bytes": args.sample_max_bytes,
              "prompts": samples, "output_dir": str(out)}
    (out / "scale_parity_samples.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


def train_tokenizer(args):
    """Train the byte-level BPE tokenizer on the recorded subset only."""
    stream = Path(args.data).expanduser().read_bytes()
    text = stream.decode("latin-1")
    t0 = time.perf_counter()
    tokenizer = fit_bpe_tokenizer(text, vocab_size=args.bpe_vocab)
    out = Path(args.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out / "tokenizer.json"))
    meta = {"vocab_size": tokenizer.get_vocab_size(), "requested": args.bpe_vocab,
            "trained_on": str(Path(args.data).expanduser()),
            "train_bytes": len(stream), "seconds": time.perf_counter() - t0,
            "command": ("scale_parity.py --train-tokenizer "
                        f"--data {args.data} --bpe_vocab {args.bpe_vocab} "
                        f"--output_dir {args.output_dir}")}
    (out / "tokenizer_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


class _ValidatingParser(argparse.ArgumentParser):
    """ArgumentParser that validates Stage-3 invariants at parse time.

    The test suite drives validation through ``parse_args`` (SystemExit on bad
    input), so the checks live here rather than in ``main``: ``--group-size``
    must be >= 1, and ``--eval_every`` needs a held-out stream to score against.
    """

    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if parsed.group_size < 1:
            self.error("--group-size must be >= 1")
        # Trajectory scoring needs held-out windows; skip for the dataset-free
        # modes (--sample, --train-tokenizer).
        if (parsed.eval_every > 0 and not parsed.val_data
                and not parsed.sample and not parsed.train_tokenizer):
            self.error("--eval_every requires --val_data (trajectory scoring "
                       "needs held-out windows)")
        return parsed


def build_parser():
    parser = _ValidatingParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, default="pixel")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--data", default=None,
                        help="recorded train stream (.bin); not needed for --sample")
    parser.add_argument("--val_data", default=None, help="recorded val stream (.bin)")
    parser.add_argument("--tokenizer", default=None,
                        help="BPE tokenizer dir (required for --arm bpe)")
    parser.add_argument("--train-tokenizer", action="store_true",
                        help="train the BPE tokenizer on --data and exit")
    parser.add_argument("--bpe_vocab", type=int, default=BPE_VOCAB_SIZE)
    parser.add_argument("--c4_path", default=None,
                        help="C4 validation parquet (enables the C4 metric)")
    parser.add_argument("--c4_rows", type=int, default=DEFAULT_C4_ROWS,
                        help="recorded row indices 0..c4_rows-1")
    parser.add_argument("--block_bytes", type=int, default=DEFAULT_BLOCK_BYTES)
    parser.add_argument("--eval_block_bytes", type=int,
                        default=DEFAULT_EVAL_BLOCK_BYTES)
    parser.add_argument("--eval_windows", type=int, default=None,
                        help="cap held-out windows (default: all available)")
    parser.add_argument("--no_eval", action="store_true")
    parser.add_argument("--eval_only", action="store_true",
                        help="evaluate the checkpoint in --output_dir without training")
    parser.add_argument("--sample", action="store_true",
                        help="write greedy generation samples for the checkpoint "
                             "in --output_dir (S4 report; needs no datasets)")
    parser.add_argument("--sample_context_bytes", type=int, default=384)
    parser.add_argument("--sample_max_bytes", type=int, default=96)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--optimizer", default="adamw_bnb_8bit",
                        choices=["adamw_bnb_8bit", "adafactor"])
    parser.add_argument("--hidden_size", type=int, default=DEFAULT_BACKBONE["hidden_size"])
    parser.add_argument("--layers", type=int, default=DEFAULT_BACKBONE["num_hidden_layers"])
    parser.add_argument("--heads", type=int, default=DEFAULT_BACKBONE["num_attention_heads"])
    parser.add_argument("--kv_heads", type=int, default=DEFAULT_BACKBONE["num_key_value_heads"])
    parser.add_argument("--intermediate", type=int, default=None,
                        help="override the solved intermediate width (scaling "
                             "probe); the param pin then targets the model's own "
                             "declared count instead of the 8B parity target")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--mem_floor_gib", type=float, default=4.0)
    parser.add_argument("--group-size", type=int, default=3,
                        help="pixel group size G (Stage 3): bytes packed per "
                             "position; the G=3 default reproduces the "
                             "historical RGB packing bit-for-bit")
    parser.add_argument("--eval_every", type=int, default=0,
                        help="mid-training held-out eval cadence in optimizer "
                             "steps (0 = off); appends trajectory.jsonl")
    parser.add_argument("--output_dir", required=True)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    backbone = dict(hidden_size=args.hidden_size, num_hidden_layers=args.layers,
                    num_attention_heads=args.heads, num_key_value_heads=args.kv_heads)

    if args.train_tokenizer:
        train_tokenizer(args)
        return
    if args.sample:
        if args.arm == "bpe" and not args.tokenizer:
            parser.error("--arm bpe requires --tokenizer")
        sample_checkpoint(args, backbone)
        return
    if not args.data:
        parser.error("--data is required")
    if args.arm == "bpe" and not args.tokenizer:
        parser.error("--arm bpe requires --tokenizer")
    if args.eval_only:
        eval_checkpoint(args, backbone)
        return
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    train_arm(args, backbone)


if __name__ == "__main__":
    main()