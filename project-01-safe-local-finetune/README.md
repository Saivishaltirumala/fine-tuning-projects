# Project 01: Safe Local Fine-Tuning (Crash-Proof Edition)

Learn the complete HuggingFace fine-tuning stack without risking your laptop.

## What This Teaches

| Library | Role | What You'll See |
|---------|------|----------------|
| `transformers` | Load model + tokenizer | AutoModelForCausalLM, AutoTokenizer |
| `peft` | Inject LoRA adapters | LoraConfig, get_peft_model, trainable param % |
| `trl` | Run the training loop | SFTTrainer, SFTConfig |
| `datasets` | Load local JSONL data | load_dataset("json", data_files=...) |

## The Stack

```
┌─────────────────────────────────────────────────┐
│  TRL (SFTTrainer)        ← training algorithm   │
│  PEFT (LoRA)             ← adapter injection     │
│  Transformers (model)    ← model + tokenizer     │
│  PyTorch (torch)         ← tensor engine         │
└─────────────────────────────────────────────────┘
```

## Safety Guarantees

| Setting | Value | Why |
|---------|-------|-----|
| Model | `hf-internal-testing/tiny-random-GPT2` (~500KB) | Not a real LLM, same architecture, zero risk |
| Device | CPU only (`use_cpu=True` + `device_map="cpu"`) | No GPU/MPS memory issues |
| Steps | 1 gradient update | Proves pipeline works, finishes instantly |
| Batch | 1 sample | Minimum RAM usage |
| Saving | Disabled (`save_strategy="no"`) | No heavy checkpoint files on disk |
| Peak RAM | < 100MB | Safe for any laptop |

## LoRA Hyperparameters Explained

| Parameter | Value | What It Does |
|-----------|-------|-------------|
| `r` (rank) | 8 | Size of adapter matrices. Low = fewer params, high = more capacity. 8 is the standard default. |
| `lora_alpha` | 16 | Scaling factor. Effective scale = alpha/r = 2.0. Amplifies LoRA corrections so they matter early in training. Rule of thumb: alpha = 2×r. |
| `lora_dropout` | 0.1 | Anti-memorization. Randomly disables 10% of LoRA neurons each step, forcing knowledge to spread. Off at inference. |
| `target_modules` | `["c_attn", "c_proj"]` | Which layers get LoRA. Attention layers control what the model focuses on — best learning per parameter. Names differ per model (GPT-2: c_attn/c_proj, LLaMA: q_proj/k_proj/v_proj/o_proj). |

## Run

```bash
cd project-01-safe-local-finetune
python train.py
```

### Expected Output

```
STEP 1: Loaded 5 samples from data/train.jsonl
STEP 2: Loaded tiny-random-GPT2 (111,968 params) on CPU
STEP 3: Applied LoRA → 14,080 trainable (11.17%)
STEP 4: Created SFTTrainer
STEP 5: Trained 1 step in ~0.06 seconds
STEP 6: Loss = 6.9379
STEP 7: Verified LoRA weights were updated
```

## Files

```
project-01-safe-local-finetune/
├── train.py              # Complete fine-tuning script (heavily commented)
├── data/
│   └── train.jsonl       # 5 sample prompt-completion pairs
└── README.md
```

## Data Format

Each line in `data/train.jsonl`:
```json
{"prompt": "What is LoRA?", "completion": "LoRA is a parameter-efficient..."}
```

Formatted into training text as:
```
### Question:
What is LoRA?

### Answer:
LoRA is a parameter-efficient...
```

## What to Try Next

1. Increase `max_steps` to 10 — watch the loss decrease
2. Swap model to `"gpt2"` — real 124M param model (~500MB)
3. Enable saving: `save_strategy="steps"`, `save_steps=5`
4. Change LoRA rank: try `r=4` vs `r=16` vs `r=32`
5. Add more data to `train.jsonl`
