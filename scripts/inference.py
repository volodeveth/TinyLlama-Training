"""
Step D: Inference Script
- Loads the fine-tuned LoRA model
- Simple interactive chat loop
"""

import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADAPTER_PATH = PROJECT_ROOT / "models" / "tinyllama-lora"
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9


def load_model():
    """Load base model + LoRA adapter."""
    print(f"Loading tokenizer from {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model: {BASE_MODEL}...")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )

    if ADAPTER_PATH.exists():
        print(f"Loading LoRA adapter from {ADAPTER_PATH}...")
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
        model = model.merge_and_unload()  # Merge for faster inference
        print("LoRA adapter merged.")
    else:
        print(f"WARNING: No adapter found at {ADAPTER_PATH}")
        print("Running base model without fine-tuning.")

    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str) -> str:
    """Generate a response for the given prompt."""
    formatted = (
        f"### Instruction:\n{prompt}\n\n"
        f"### Response:\n"
    )

    inputs = tokenizer(formatted, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            do_sample=True,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.pad_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the response part
    if "### Response:" in response:
        response = response.split("### Response:")[-1].strip()

    return response


def chat_loop(model, tokenizer):
    """Interactive chat loop."""
    print("\n" + "=" * 50)
    print("TINYLLAMA CHAT (type 'quit' to exit)")
    print("=" * 50 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        print("Thinking...")
        response = generate_response(model, tokenizer, user_input)
        print(f"Bot: {response}\n")


def main():
    torch.set_num_threads(2)
    model, tokenizer = load_model()
    chat_loop(model, tokenizer)


if __name__ == "__main__":
    main()
