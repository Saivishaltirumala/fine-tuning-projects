# Project 02: QLoRA Basics — 4-bit Quantized Fine-Tuning

Learn how QLoRA works: load a model in 4-bit precision, then fine-tune with LoRA adapters. Covers both single and double quantization.

## What This Teaches

| Concept | What You'll Learn |
|---------|-------------------|
| Quantization | What it is, why it saves memory, how 4-bit works |
| NF4 vs FP4 | Why NormalFloat4 is better than naive Float4 for neural nets |
| Double Quantization | Quantize the quantization scales for ~0.4 bits/param extra savings |
| BitsAndBytesConfig | The 4 flags that control QLoRA quantization |
| prepare_model_for_kbit_training | Why you need it (gradient checkpointing, fp32 norms, input gradients) |
| Memory math | Concrete numbers: LoRA vs QLoRA for 1B, 7B, 13B, 70B models |

## The Stack

```
┌─────────────────────────────────────────────────┐
│  TRL (SFTTrainer)        ← training algorithm   │
│  PEFT (LoRA)             ← adapter injection     │
│  bitsandbytes (4-bit)    ← weight quantization   │  ← NEW
│  Transformers (model)    ← model + tokenizer     │
│  PyTorch (torch)         ← tensor engine         │
└─────────────────────────────────────────────────┘
```

## Dual-Mode: Works on Any Hardware

| Hardware | What Happens |
|----------|-------------|
| **CUDA GPU** (Colab T4, RTX 3060+) | Real QLoRA: loads TinyLlama-1.1B in 4-bit, trains with quantized weights |
| **CPU / Mac** | Demo mode: loads tiny dummy model, trains with standard LoRA, teaches all QLoRA concepts via printed explanations |

**Why?** `bitsandbytes` 4-bit quantization uses custom CUDA kernels — there's no CPU fallback. But the concepts are hardware-independent, so the script teaches them either way.

## QLoRA vs LoRA — The Key Difference

```
LoRA:   Load model (fp16, 14GB for 7B) → freeze → add adapters → train
QLoRA:  Load model (4-bit, ~4.5GB for 7B) → prepare → add adapters → train
                     ^^^^^^^^^^^^^^^^^^^^
                     This is the only difference!
```

The saved LoRA adapters are identical in both cases. QLoRA only affects how the frozen base model is stored in memory during training.

## BitsAndBytesConfig — The 4 Flags

```python
BitsAndBytesConfig(
    load_in_4bit=True,                    # master switch: enable 4-bit
    bnb_4bit_quant_type="nf4",            # NF4 > FP4 for neural nets
    bnb_4bit_compute_dtype=torch.bfloat16, # math precision during forward pass
    bnb_4bit_use_double_quant=True,       # quantize the scales too (free savings)
)
```

## Run

### On your laptop (CPU demo):
```bash
cd project-02-qlora-basics
python train.py
```

### On Google Colab (real QLoRA):
1. Upload this folder to Colab
2. Runtime → Change runtime type → T4 GPU
3. `!pip install torch transformers peft trl bitsandbytes datasets accelerate`
4. `!python train.py`

## Files

```
project-02-qlora-basics/
├── train.py              # Complete QLoRA script (heavily commented)
├── data/
│   └── train.jsonl       # 7 sample prompt-completion pairs about quantization
└── README.md
```

## Memory Comparison

| Model | Full fp16 | LoRA fp16 | QLoRA 4-bit | Savings |
|-------|-----------|-----------|-------------|---------|
| 1.1B  | 2.2 GB    | 2.2 GB    | ~0.7 GB     | ~3x     |
| 7B    | 14.0 GB   | 14.0 GB   | ~4.5 GB     | ~3x     |
| 13B   | 26.0 GB   | 26.0 GB   | ~8.0 GB     | ~3x     |
| 70B   | 140.0 GB  | 140.0 GB  | ~38.0 GB    | ~3.7x   |

## What to Try Next

1. Run on Colab with a T4 GPU to see real 4-bit quantization
2. Compare `"nf4"` vs `"fp4"` quant types — check the loss difference
3. Toggle `bnb_4bit_use_double_quant` and compare GPU memory
4. Try `bnb_4bit_compute_dtype=torch.float16` vs `torch.bfloat16`
5. Swap model to `"mistralai/Mistral-7B-v0.1"` on Colab (~6GB in 4-bit)
