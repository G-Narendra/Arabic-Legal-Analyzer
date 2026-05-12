"""
QLoRA Fine-Tuning Script for Arabic Legal Document Analyzer.

Model: Qwen/Qwen2.5-7B-Instruct
Method: QLoRA (4-bit quantization + LoRA adapters)
Hardware: Google Colab T4 (free) or A100

Run on Colab:
  !pip install -q transformers datasets peft bitsandbytes accelerate trl
  !python scripts/finetune.py

Or use the Colab notebook: notebooks/finetune_arabic_legal.ipynb
"""
import os
import json
from pathlib import Path

# ── CONFIG ───────────────────────────────────────────────────────────────────

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"   # Strong Arabic + instruction following
OUTPUT_DIR = "./outputs/qwen25_arabic_legal_lora"
DATA_DIR   = "./data/processed"

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

TRAINING_ARGS = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,    # Effective batch = 16
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "fp16": True,                         # Use bf16=True on A100
    "logging_steps": 10,
    "save_steps": 100,
    "eval_steps": 100,
    "evaluation_strategy": "steps",
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "report_to": "none",
    "output_dir": OUTPUT_DIR,
}

BNB_CONFIG = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "float16",
    "bnb_4bit_use_double_quant": True,
}

# ── PROMPT FORMAT ─────────────────────────────────────────────────────────────

def format_prompt(instruction: str, input_text: str, output: str = "") -> str:
    """Qwen2.5 instruction format."""
    if output:
        return (
            f"<|im_start|>system\nأنت محلل قانوني متخصص في القانون الإماراتي.<|im_end|>\n"
            f"<|im_start|>user\n{instruction}\n\n{input_text}<|im_end|>\n"
            f"<|im_start|>assistant\n{output}<|im_end|>"
        )
    return (
        f"<|im_start|>system\nأنت محلل قانوني متخصص في القانون الإماراتي.<|im_end|>\n"
        f"<|im_start|>user\n{instruction}\n\n{input_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def load_jsonl(path: str):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def main():
    # Guard: imports only when actually running (not on local CPU-only machine)
    try:
        import torch
        from transformers import (
            AutoTokenizer, AutoModelForCausalLM,
            BitsAndBytesConfig, TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from trl import SFTTrainer
        from datasets import Dataset
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install: pip install transformers peft bitsandbytes trl accelerate datasets")
        return

    if not torch.cuda.is_available():
        print("⚠ No GPU detected. This script requires a CUDA GPU.")
        print("Run on Google Colab: https://colab.research.google.com")
        print("Open notebooks/finetune_arabic_legal.ipynb")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load data
    train_data = load_jsonl(f"{DATA_DIR}/train.jsonl")
    val_data   = load_jsonl(f"{DATA_DIR}/val.jsonl")
    print(f"Train: {len(train_data)} | Val: {len(val_data)}")

    # Format for SFT
    def format_batch(examples):
        return {"text": [
            format_prompt(ex["instruction"], ex["input"], ex["output"])
            for ex in examples
        ]}

    train_dataset = Dataset.from_list(train_data)
    val_dataset   = Dataset.from_list(val_data)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model in 4-bit
    bnb_config = BitsAndBytesConfig(**BNB_CONFIG)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_config = LoraConfig(**LORA_CONFIG)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Train
    training_args = TrainingArguments(**TRAINING_ARGS)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=2048,
        packing=False,
    )

    print("\nStarting fine-tuning...")
    trainer.train()

    # Save final LoRA weights
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\nLoRA weights saved to: {OUTPUT_DIR}")
    print("\nTo merge weights and export GGUF:")
    print("  python scripts/merge_and_export.py")


if __name__ == "__main__":
    main()
