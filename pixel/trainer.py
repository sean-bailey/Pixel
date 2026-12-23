import os
import threading
import time

import torch
from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments

from .configuration_pixel import PixelConfig
from .data import PixelDataCollator
from .modeling_pixel import PixelForCausalLM


def install_memory_watchdog(floor_gib=4.0, interval=5.0):
    """Abort this process if system available memory drops below ``floor_gib``.

    Unified-memory machines (DGX Spark GB10) can hang hard when CUDA driver
    allocations exhaust the whole system — cgroup ``MemoryMax`` limits do not
    reliably account for driver-side allocations. This watchdog is the last
    line of defence: it kills the training process (never the machine) before
    available memory runs out. Linux-only (reads /proc/meminfo); a no-op
    elsewhere.
    """
    if not os.path.exists("/proc/meminfo"):
        return None

    def check():
        while True:
            time.sleep(interval)
            try:
                with open("/proc/meminfo") as stream:
                    for line in stream:
                        if line.startswith("MemAvailable:"):
                            available_gib = int(line.split()[1]) / 1048576
                            break
                    else:
                        continue
            except OSError:
                return
            if available_gib < floor_gib:
                print(f"\nMEMORY WATCHDOG: available {available_gib:.1f} GiB < "
                      f"{floor_gib:.1f} GiB floor; aborting to protect the machine",
                      flush=True)
                os._exit(70)

    thread = threading.Thread(target=check, daemon=True)
    thread.start()
    return thread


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