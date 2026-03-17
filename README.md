# TinyLlama LoRA Fine-Tuning Pipeline

Minimal end-to-end pipeline for fine-tuning TinyLlama-1.1B with LoRA on CPU (8GB RAM).

## Project Structure

```
llama/
├── run.py                    # Master runner (all steps)
├── train.py                  # Training script
├── requirements.txt          # Python dependencies
├── data/
│   ├── raw.txt               # Raw training text
│   ├── dataset.json          # Generated instruction dataset
│   └── hf_dataset/           # HuggingFace Dataset format
├── scripts/
│   ├── prepare_data.py       # Data processing pipeline
│   ├── inference.py          # Chat with fine-tuned model
│   └── merge_and_export.py   # Merge LoRA for GGUF export
└── models/
    ├── tinyllama-lora/       # LoRA adapter weights
    └── tinyllama-merged/     # Full merged model
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full pipeline (data prep + training)
python run.py all

# 3. Chat with your model
python run.py infer
```

## Step-by-Step

```bash
# Data processing only
python run.py data

# Training only (requires data step first)
python run.py train

# Inference
python run.py infer

# Merge LoRA into base model (for GGUF export)
python run.py merge
```

## Memory Optimization Tips

The pipeline is configured for 8GB RAM / CPU-only:

| Setting | Value | Why |
|---------|-------|-----|
| `batch_size` | 1 | Minimal memory |
| `gradient_accumulation` | 4 | Simulates batch=4 |
| `gradient_checkpointing` | True | Trades speed for memory |
| `max_seq_length` | 256 | Short sequences = less RAM |
| `lora_r` | 8 | Small rank = fewer parameters |
| `target_modules` | q_proj, v_proj | Only 2 modules = less memory |
| `torch threads` | 2 | Prevents CPU overload |
| `float32` | Yes | CPU doesn't support fp16 |

If you still run out of memory:
- Reduce `MAX_SEQ_LENGTH` to 128 in `train.py`
- Reduce `LORA_R` to 4
- Set `gradient_accumulation_steps` to 8
- Use fewer training examples in `data/raw.txt`

## Export to GGUF (for llama.cpp)

### Step 1: Merge LoRA adapter

```bash
python run.py merge
```

### Step 2: Install llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
pip install -r requirements.txt

# Build (CPU only)
cmake -B build
cmake --build build --config Release
```

### Step 3: Convert to GGUF

```bash
# Convert merged model to GGUF f16
python llama.cpp/convert_hf_to_gguf.py \
  models/tinyllama-merged \
  --outfile models/tinyllama.gguf \
  --outtype f16

# Quantize to Q4_K_M (recommended for 8GB RAM)
./llama.cpp/build/bin/llama-quantize \
  models/tinyllama.gguf \
  models/tinyllama-q4km.gguf \
  Q4_K_M
```

### Step 4: Run with llama.cpp

```bash
# Interactive chat
./llama.cpp/build/bin/llama-cli \
  -m models/tinyllama-q4km.gguf \
  -n 256 \
  --temp 0.7 \
  -p "### Instruction:\nExplain Python decorators\n\n### Response:\n"

# Or start a server
./llama.cpp/build/bin/llama-server \
  -m models/tinyllama-q4km.gguf \
  --host 0.0.0.0 \
  --port 8080
```

### Quantization Options

| Format | Size (~) | Quality | Speed | RAM |
|--------|----------|---------|-------|-----|
| F16 | 2.2 GB | Best | Slow | 4+ GB |
| Q8_0 | 1.2 GB | Great | Fast | 2+ GB |
| Q4_K_M | 0.7 GB | Good | Fastest | 1+ GB |
| Q4_0 | 0.6 GB | OK | Fastest | 1 GB |

For 8GB RAM, use **Q4_K_M** — best quality/size balance.

## Customization

### Use your own data

Replace `data/raw.txt` with your text, then:

```bash
python run.py all
```

### Adjust training

Edit constants in `train.py`:

```python
LORA_R = 16              # Higher rank = more capacity (more memory)
MAX_SEQ_LENGTH = 512     # Longer context (more memory)
TRAIN_CONFIG["num_train_epochs"] = 3  # More epochs
```

### Use a different base model

Change `MODEL_NAME` in `train.py` and `BASE_MODEL` in `scripts/inference.py`:

```python
# Other small models that work on CPU:
MODEL_NAME = "microsoft/phi-2"              # 2.7B — needs 16GB
MODEL_NAME = "Qwen/Qwen2-0.5B"             # 0.5B — very fast
MODEL_NAME = "HuggingFaceTB/SmolLM-360M"   # 360M — fastest
```
