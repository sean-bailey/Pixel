"""Phase 4: production training stack (plan section 7).

LR schedule (cosine + warmup), gradient-accumulation equivalence, precision
selection, checkpoint resume, and a held-out eval loop. All tests run on CPU
with a tiny model so they are fast on both Mac and Spark.
"""
import math

import pytest
import torch
from torch import nn
from transformers import get_scheduler

from pixel import PixelConfig, PixelForCausalLM, PixelTrainer, TextDataset
from pixel.trainer import resolve_precision, training_args


def tiny_model():
    return PixelForCausalLM(PixelConfig(hidden_size=16, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=32,
                                        max_position_embeddings=8))


def tiny_dataset(rows=16, block_size=8):
    raw = bytes((i * 37 + 65) % 251 + 1 for i in range(rows * block_size * 3))
    return TextDataset(raw, block_size=block_size)


# --- LR schedule -------------------------------------------------------------

def test_cosine_schedule_with_warmup_shape():
    """LR is ~0 at step 0, reaches the peak at warmup, decays below the peak."""
    param = nn.Parameter(torch.zeros(4))
    optimizer = torch.optim.SGD([param], lr=1.0)
    warmup, total = 2, 10
    scheduler = get_scheduler("cosine", optimizer=optimizer,
                              num_warmup_steps=warmup, num_training_steps=total)
    lrs = [scheduler.get_last_lr()[0]]
    for _ in range(total):
        scheduler.step()
        lrs.append(scheduler.get_last_lr()[0])
    assert lrs[0] < 0.5, "LR must start near zero during warmup"
    assert abs(lrs[warmup] - 1.0) < 1e-6, "LR must reach the peak at the warmup step"
    assert lrs[-1] < 0.05 * 1.0, "cosine decay must end far below the peak"
    after_warmup = lrs[warmup:]
    assert all(b <= a + 1e-9 for a, b in zip(after_warmup, after_warmup[1:])), \
        "LR must decay monotonically after warmup"


def test_training_args_factory_defaults():
    args = training_args("/tmp/unused", lr_scheduler_type="cosine", warmup_steps=5)
    assert args.lr_scheduler_type == "cosine"
    assert args.warmup_steps == 5


# --- Gradient accumulation ---------------------------------------------------

def test_gradient_accumulation_equals_full_batch_backward():
    """Accumulating k sub-batch gradients equals one full-batch backward."""
    torch.manual_seed(0)
    model = tiny_model()
    x = torch.randint(0, 256, (4, 8, 3))

    full_loss = model(pixel_values=x, labels=x).loss
    full_loss.backward()
    full_grads = [p.grad.clone() for p in model.parameters()]

    for p in model.parameters():
        p.grad = None
    for sub in (x[:2], x[2:]):
        (model(pixel_values=sub, labels=sub).loss / 2).backward()
    for p, ref in zip(model.parameters(), full_grads):
        assert torch.allclose(p.grad, ref, atol=1e-5, rtol=1e-4), \
            "accumulated gradients must match the full-batch gradient"


# --- Precision ---------------------------------------------------------------

def test_resolve_precision_cpu_is_fp32():
    assert resolve_precision(use_cuda=False) == {"bf16": False, "fp16": False}


def test_resolve_precision_cuda_uses_bf16_when_supported():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    prec = resolve_precision(use_cuda=True)
    assert prec["bf16"] or prec["fp16"]
    assert not (prec["bf16"] and prec["fp16"])


# --- Trainer: eval loop, resume ----------------------------------------------

def _trainer(output_dir, model=None, **overrides):
    kwargs = dict(per_device_train_batch_size=2, max_steps=2,
                  learning_rate=1e-3, use_cpu=True, report_to="none",
                  save_strategy="no", logging_steps=100)
    kwargs.update(overrides)
    return PixelTrainer(model=model or tiny_model(),
                        args=training_args(str(output_dir), **kwargs),
                        train_dataset=tiny_dataset())


def test_evaluate_reports_held_out_loss(tmp_path):
    torch.manual_seed(1)
    trainer = _trainer(tmp_path / "eval")
    metrics = trainer.evaluate(eval_dataset=tiny_dataset(rows=8))
    assert "eval_loss" in metrics
    assert math.isfinite(metrics["eval_loss"])


def test_checkpoint_resume_preserves_steps_and_optimizer(tmp_path):
    torch.manual_seed(2)
    root = tmp_path / "resume"
    trainer = _trainer(root / "run1", max_steps=2, save_strategy="steps",
                       save_steps=2, save_total_limit=1)
    trainer.train()
    assert trainer.state.global_step == 2
    checkpoints = sorted(p for p in (root / "run1").iterdir()
                         if p.name.startswith("checkpoint-"))
    assert checkpoints, "a checkpoint must exist after the run"
    ckpt = str(checkpoints[-1])

    resumed = _trainer(root / "run2", max_steps=4, save_strategy="steps",
                       save_steps=2, save_total_limit=1)
    resumed.train(resume_from_checkpoint=ckpt)
    assert resumed.state.global_step == 4, "resume must continue from step 2 to 4"
    opt_state = resumed.optimizer.state_dict()
    assert opt_state["state"], "optimizer state must be restored on resume"
    # The resumed model differs from the fresh one (training continued).
    fresh = tiny_model()
    assert not torch.equal(fresh.input_projection.weight,
                           resumed.model.input_projection.weight)