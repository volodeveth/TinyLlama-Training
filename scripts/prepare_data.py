"""
Step A+B: Data Processing & Dataset Creation
- Loads raw text from data/raw.txt
- Cleans text (removes duplicates, normalizes whitespace)
- Splits into chunks with overlap
- Generates instruction dataset (JSON)
- Converts to HuggingFace Dataset format
"""

import json
import re
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw.txt"
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.json"
HF_DATASET_PATH = PROJECT_ROOT / "data" / "hf_dataset"

CHUNK_SIZE = 300       # characters per chunk
CHUNK_OVERLAP = 50     # overlap between chunks


def load_raw_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def clean_text(text: str) -> str:
    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    # Remove duplicate paragraphs
    paragraphs = text.split("\n\n")
    seen = set()
    unique = []
    for p in paragraphs:
        normalized = p.strip().lower()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(p.strip())

    return "\n\n".join(unique)


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            last_period = chunk.rfind(".")
            if last_period > chunk_size // 2:
                end = start + last_period + 1
                chunk = text[start:end]

        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if len(c) > 20]


def generate_instruction_dataset(chunks: list[str]) -> list[dict]:
    """Generate instruction/input/output triplets from text chunks."""
    dataset = []

    templates = [
        {
            "instruction": "Summarize the following text about Python.",
            "make_output": lambda c: f"This text discusses: {c[:100].strip()}..."
        },
        {
            "instruction": "What is the main topic discussed in this passage?",
            "make_output": lambda c: f"The main topic is about {_extract_topic(c)}."
        },
        {
            "instruction": "Explain the following Python concept in simple terms.",
            "make_output": lambda c: c
        },
        {
            "instruction": "Rewrite this technical text in a concise way.",
            "make_output": lambda c: " ".join(c.split()[:30]) + "..."
        },
    ]

    for i, chunk in enumerate(chunks):
        template = templates[i % len(templates)]
        entry = {
            "instruction": template["instruction"],
            "input": chunk,
            "output": template["make_output"](chunk),
        }
        dataset.append(entry)

    return dataset


def _extract_topic(text: str) -> str:
    words = text.split()[:10]
    return " ".join(words).rstrip(".,;:")


def format_for_training(example: dict) -> str:
    """Format a single example into the Alpaca prompt template."""
    if example["input"].strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )


def save_hf_dataset(dataset: list[dict], path: Path):
    """Convert to HuggingFace Dataset and save to disk."""
    try:
        from datasets import Dataset
        # Add formatted text column
        for entry in dataset:
            entry["text"] = format_for_training(entry)
        hf_dataset = Dataset.from_list(dataset)
        hf_dataset.save_to_disk(str(path))
        print(f"HuggingFace Dataset saved to {path}")
        print(f"  Columns: {hf_dataset.column_names}")
        print(f"  Rows: {len(hf_dataset)}")
    except ImportError:
        print("WARNING: 'datasets' not installed. Skipping HF Dataset export.")
        print("  Install with: pip install datasets")


def main():
    print("=" * 50)
    print("DATA PROCESSING PIPELINE")
    print("=" * 50)

    # Step 1: Load
    print("\n[1/5] Loading raw text...")
    raw_text = load_raw_text(RAW_PATH)
    print(f"  Loaded {len(raw_text)} characters")

    # Step 2: Clean
    print("[2/5] Cleaning text...")
    clean = clean_text(raw_text)
    print(f"  Cleaned to {len(clean)} characters")

    # Step 3: Chunk
    print("[3/5] Splitting into chunks...")
    chunks = split_into_chunks(clean)
    print(f"  Created {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Step 4: Generate instruction dataset
    print("[4/5] Generating instruction dataset...")
    dataset = generate_instruction_dataset(chunks)
    print(f"  Generated {len(dataset)} instruction examples")

    # Save JSON
    os.makedirs(DATASET_PATH.parent, exist_ok=True)
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print(f"  Saved to {DATASET_PATH}")

    # Step 5: Convert to HF Dataset
    print("[5/5] Converting to HuggingFace Dataset...")
    save_hf_dataset(dataset, HF_DATASET_PATH)

    # Preview
    print("\n--- Sample entry ---")
    print(json.dumps(dataset[0], indent=2, ensure_ascii=False)[:500])

    print("\nDone!")


if __name__ == "__main__":
    main()
