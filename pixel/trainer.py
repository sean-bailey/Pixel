import torch
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments

from .configuration_pixel import PixelConfig
from .data import PixelDataCollator
from .modeling_pixel import PixelForCausalLM


class PixelTrainer(Trainer):
    """Training stack for the RGB pixel LM.

    The model computes its own conditional-channel loss, so ``compute_loss``
    simply forwards to the model; the held-out eval loop reports ``eval_loss``
    through the standard ``evaluate`` path.
    """

    def __init__(self, *args, **kwargs):
        if len(args) < 3:
            kwargs.setdefault("data_collator", PixelDataCollator())
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


def register_auto_classes():
    """Register Pixel with Transformers in-process and for saved checkpoints."""
    try:
        AutoConfig.register(PixelConfig.model_type, PixelConfig)
    except ValueError:
        pass
    try:
        AutoModelForCausalLM.register(PixelConfig, PixelForCausalLM)
    except ValueError:
        pass
    PixelConfig.register_for_auto_class("AutoConfig")
    PixelForCausalLM.register_for_auto_class("AutoModelForCausalLM")


def resolve_precision(use_cuda):
    """Pick mixed-precision flags: bf16 on capable NVIDIA, fp16 on older
    CUDA, plain fp32 on CPU/other devices."""
    if not use_cuda:
        return {"bf16": False, "fp16": False}
    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # Older PyTorch has no emulation flag.
        bf16 = torch.cuda.is_bf16_supported()
    return {"bf16": bool(bf16), "fp16": not bf16}


def training_args(output_dir, **kwargs):
    """Production defaults: cosine schedule, explicit warmup, step-based
    save/eval, no report integrations unless asked for."""
    defaults = dict(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        learning_rate=3e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        weight_decay=0.01,
        gradient_accumulation_steps=1,
        num_train_epochs=1,
        logging_steps=10,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )
    defaults.update(kwargs)
    return TrainingArguments(**defaults)