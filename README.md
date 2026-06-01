# Fine-Tuning Projects

A progressive, hands-on collection of LLM fine-tuning projects using the HuggingFace ecosystem (Transformers + PEFT + TRL).

## The Stack

```
┌─────────────────────────────────────────────────┐
│  TRL (SFTTrainer)        ← training algorithm   │
│  PEFT (LoRA)             ← adapter injection     │
│  Transformers (model)    ← model + tokenizer     │
│  PyTorch (torch)         ← tensor engine         │
└─────────────────────────────────────────────────┘
```

## Projects

| # | Project | Concepts Covered | Location |
|---|---------|-----------------|----------|
| 01 | Safe Local Fine-Tuning | Transformers + PEFT + TRL stack, LoRA config (rank, alpha, dropout, target modules), SFTTrainer, CPU-safe, crash-proof | `project-01-safe-local-finetune/` |

## Setup

```bash
cd 14-fine-tuning-projects
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running Projects

Each project has its own folder with a `train.py` entry point:

```bash
cd project-01-safe-local-finetune
python train.py
```
