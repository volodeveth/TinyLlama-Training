"""
Step E: Merge LoRA adapter into base model and save full model.
This is a prerequisite for GGUF conversion.
"""

import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADAPTER_PATH = PROJECT_ROOT / "models" / "tinyllama-lora"
MERGED_PATH = PROJECT_ROOT / "models" / "tinyllama-merged"
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main():
    print("Loading base model...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )

    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))

    print("Merging weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to {MERGED_PATH}...")
    model.save_pretrained(str(MERGED_PATH))
    tokenizer.save_pretrained(str(MERGED_PATH))

    print("Done! Merged model ready for GGUF conversion.")
    print(f"\nNext step: convert to GGUF format (see README)")


if __name__ == "__main__":
    main()
