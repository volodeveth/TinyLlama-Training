"""
Step C: Training Script
- Fine-tunes TinyLlama-1.1B with LoRA (PEFT)
- Optimized for CPU-only, 8GB RAM
- Uses HuggingFace Transformers + PEFT
"""

import os
import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.json"
HF_DATASET_PATH = PROJECT_ROOT / "data" / "hf_dataset"
OUTPUT_DIR = PROJECT_ROOT / "models" / "tinyllama-lora"

# === Model Config ===
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MAX_SEQ_LENGTH = 256  # Keep short for CPU/RAM

# === LoRA Config ===
LORA_R = 8            # Low rank — smaller = less memory
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]  # Minimal target modules

# === Training Config (CPU-optimized) ===
TRAIN_CONFIG = {
    "num_train_epochs": 1,           # Start with 1 epoch
    "per_device_train_batch_size": 1, # Minimal batch size
    "gradient_accumulation_steps": 4, # Simulate larger batch
    "learning_rate": 2e-4,
    "warmup_steps": 5,
    "logging_steps": 1,
    "save_steps": 50,
    "save_total_limit": 2,
    "fp16": False,                    # CPU doesn't support fp16
    "bf16": False,
    "optim": "adamw_torch",
    "max_grad_norm": 0.3,
    "weight_decay": 0.001,
    "lr_scheduler_type": "cosine",
    "dataloader_num_workers": 0,      # Avoid multiprocessing issues on Windows
    "gradient_checkpointing": True,   # Save memory at cost of speed
    "report_to": "none",
}


def format_example(example: dict) -> str:
    """Format to Alpaca-style prompt."""
    if example.get("input", "").strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def load_dataset() -> Dataset:
    """Load dataset from JSON or HF format."""
    if HF_DATASET_PATH.exists():
        print(f"Loading HF Dataset from {HF_DATASET_PATH}")
        return Dataset.load_from_disk(str(HF_DATASET_PATH))

    print(f"Loading JSON dataset from {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    for entry in data:
        entry["text"] = format_example(entry)

    return Dataset.from_list(data)


def tokenize_dataset(dataset: Dataset, tokenizer) -> Dataset:
    """Tokenize the dataset."""
    def tokenize_fn(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return tokenized


def setup_model_and_tokenizer():
    """Load model with LoRA config for CPU training."""
    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,   # CPU requires float32
        device_map={"": "cpu"},
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    # Disable cache for gradient checkpointing compatibility
    model.config.use_cache = False

    # Apply LoRA
    print("Applying LoRA configuration...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def main():
    print("=" * 50)
    print("TINYLLAMA LoRA TRAINING (CPU)")
    print("=" * 50)

    # Limit CPU threads to avoid memory pressure
    torch.set_num_threads(2)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Load dataset
    print("\n[1/4] Loading dataset...")
    dataset = load_dataset()
    print(f"  Dataset size: {len(dataset)} examples")

    # Setup model
    print("\n[2/4] Setting up model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer()

    # Tokenize
    print("\n[3/4] Tokenizing dataset...")
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)
    print(f"  Tokenized: {len(tokenized_dataset)} examples, max_len={MAX_SEQ_LENGTH}")

    # Training
    print("\n[4/4] Starting training...")
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        **TRAIN_CONFIG,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # Save
    print("\nSaving LoRA adapter...")
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"Model saved to {OUTPUT_DIR}")

    print("\nTraining complete!")
    print(f"  Adapter saved to: {OUTPUT_DIR}")
    print(f"  To run inference: python scripts/inference.py")


if __name__ == "__main__":
    main()
