"""QLoRA fine-tune step — turns a dataset into a LoRA adapter.

Faithful to the Hackphyr recipe: 4-bit base, LoRA (r/alpha from the spec), cosine
schedule, the paper's epochs/lr/seq-len. The heavy ML stack (transformers, peft,
trl, bitsandbytes, accelerate) is behind the `train` extra and needs a GPU —
imports are guarded so the rest of the pipeline (specs, dataset) stays importable
with no ML deps installed.
"""
from __future__ import annotations

import os

from .specs import SpecializationSpec


def _require_training_stack():
    try:
        import torch  # noqa: F401
        from datasets import load_dataset  # noqa: F401
        from peft import LoraConfig  # noqa: F401
        from transformers import (  # noqa: F401
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from trl import SFTConfig, SFTTrainer  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on GPU extra
        raise RuntimeError(
            "QLoRA fine-tuning needs the training stack and a GPU:\n"
            "  pip install 'cyberbrain[train]'\n"
            f"(missing: {exc.name})"
        ) from exc


def finetune(spec: SpecializationSpec, dataset_path: str, output_dir: str) -> str:
    """Fine-tune `spec.base_model` on `dataset_path`; return the adapter dir."""
    _require_training_stack()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec.base_model, quantization_config=bnb, device_map="auto"
    )

    peft_config = LoraConfig(
        r=spec.lora_r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    dataset = load_dataset("json", data_files=dataset_path, split="train")

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=spec.epochs,
        learning_rate=spec.learning_rate,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=spec.batch_size,
        gradient_accumulation_steps=spec.grad_accum,
        max_seq_length=spec.max_seq_len,
        logging_steps=10,
        save_strategy="epoch",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()

    adapter_dir = os.path.join(output_dir, "adapter")
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    return adapter_dir
