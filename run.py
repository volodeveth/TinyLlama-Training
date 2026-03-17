"""
Master runner — executes the full pipeline sequentially.
Usage: python run.py [step]

Steps:
  all       — run everything (default)
  data      — prepare data only
  train     — train only
  infer     — run inference
  merge     — merge LoRA into base model
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = {
    "data":  [sys.executable, str(ROOT / "scripts" / "prepare_data.py")],
    "train": [sys.executable, str(ROOT / "train.py")],
    "infer": [sys.executable, str(ROOT / "scripts" / "inference.py")],
    "merge": [sys.executable, str(ROOT / "scripts" / "merge_and_export.py")],
}

PIPELINE_ORDER = ["data", "train"]


def run_step(name: str):
    print(f"\n{'='*60}")
    print(f"  STEP: {name.upper()}")
    print(f"{'='*60}\n")
    result = subprocess.run(STEPS[name])
    if result.returncode != 0:
        print(f"\nERROR: Step '{name}' failed with code {result.returncode}")
        sys.exit(1)


def main():
    step = sys.argv[1] if len(sys.argv) > 1 else "all"

    if step == "all":
        for s in PIPELINE_ORDER:
            run_step(s)
        print("\n" + "=" * 60)
        print("  PIPELINE COMPLETE")
        print("=" * 60)
        print("\nNext steps:")
        print("  python run.py infer   — chat with your model")
        print("  python run.py merge   — merge LoRA for GGUF export")
    elif step in STEPS:
        run_step(step)
    else:
        print(f"Unknown step: {step}")
        print(f"Available: {', '.join(['all'] + list(STEPS.keys()))}")
        sys.exit(1)


if __name__ == "__main__":
    main()
