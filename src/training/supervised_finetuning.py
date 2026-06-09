"""
Supervised Fine-Tuning with LoRA for Extract-0
==============================================

Implements the SFT phase from Extract-0 (Godoy, 2025), Section 2.4.

Configuration:
  Base model:  DeepSeek-R1-Distill-Qwen-7B
  Adaptation:  LoRA (r=16, alpha=32) on attention + MLP layers
  Trainable:   40.4M / 7.66B parameters (0.53%)
  LR:          1e-4 constant with 8% warmup
  Precision:   bfloat16, gradient checkpointing
  Max length:  2048 tokens

W' = W_0 + (alpha/r) * B @ A

Label masking ensures gradients only flow from the assistant response:
  labels_i = token_i if i >= start_assistant else -100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass


@dataclass
class SFTConfig:
    base_model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    learning_rate: float = 1e-4
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    epochs: int = 5
    warmup_ratio: float = 0.08
    weight_decay: float = 0.01
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj",
        "up_proj", "down_proj", "gate_proj",
    )
    max_seq_length: int = 2048
    bf16: bool = True
    gradient_checkpointing: bool = True
    output_dir: str = "models/sft_checkpoint"


ASSISTANT_MARKER = "### Assistant:"


def build_prompt(schema: str, document: str) -> str:
    return (
        "### System:\n"
        "You are an expert data extraction system. Extract structured "
        "information from documents according to the provided schema.\n"
        "Return only valid JSON that matches the schema exactly.\n\n"
        f"### User:\nSchema:\n{schema}\n\nDocument:\n{document}\n\n"
        f"{ASSISTANT_MARKER}\n"
    )


def build_labels(input_ids, tokenizer):
    """
    Mask everything before the assistant response with -100 so the model
    only learns to generate the structured output, not to memorize prompts.
    """
    text = tokenizer.decode(input_ids)
    marker_pos = text.find(ASSISTANT_MARKER)
    if marker_pos < 0:
        return [-100] * len(input_ids)
    prefix_ids = tokenizer.encode(text[: marker_pos + len(ASSISTANT_MARKER)])
    start = len(prefix_ids)
    return [-100 if i < start else tok for i, tok in enumerate(input_ids)]


def make_lora_config(cfg: SFTConfig):
    from peft import LoraConfig
    return LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def train(cfg: SFTConfig, dataset):
    """Run SFT. Requires GPU + the synthetic dataset from generate_data.py."""
    import torch
    from transformers import (AutoTokenizer, AutoModelForCausalLM,
                              TrainingArguments, Trainer)
    from peft import get_peft_model, prepare_model_for_kbit_training

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16 if cfg.bf16 else torch.float32,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, make_lora_config(cfg))
    model.print_trainable_parameters()  # ~40.4M / 7.66B = 0.53%

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.epochs,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="constant_with_warmup",
        bf16=cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        logging_steps=50,
        save_strategy="epoch",
    )

    trainer = Trainer(model=model, args=args, train_dataset=dataset, tokenizer=tokenizer)
    trainer.train()
    model.save_pretrained(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract-0 supervised fine-tuning")
    parser.add_argument("--base-model", default=SFTConfig.base_model)
    parser.add_argument("--output-dir", default=SFTConfig.output_dir)
    parser.add_argument("--epochs", type=int, default=SFTConfig.epochs)
    args = parser.parse_args()
    cfg = SFTConfig(base_model=args.base_model, output_dir=args.output_dir, epochs=args.epochs)
    print("Extract-0 SFT configuration:")
    print(f"  LoRA r={cfg.lora_rank}, alpha={cfg.lora_alpha}, lr={cfg.learning_rate}")
    print(f"  Targets: {', '.join(cfg.target_modules)}")
    print("Provide the synthetic dataset to train(cfg, dataset) to run training.")
