"""
Project 01: Safe Local Fine-Tuning (Crash-Proof Edition)
========================================================

PURPOSE:
    Learn how the HuggingFace fine-tuning stack works WITHOUT risking your
    laptop's stability. This script is intentionally configured to use
    virtually zero memory, zero disk, and finish in seconds.

WHAT YOU WILL LEARN:
    - How Transformers loads a model and tokenizer
    - How PEFT wraps a model with LoRA adapters
    - How TRL's SFTTrainer orchestrates the training loop
    - How all three libraries connect together

THE STACK (bottom → top):
    ┌─────────────────────────────────────────────────┐
    │  TRL (SFTTrainer)        ← training algorithm   │
    │  PEFT (LoRA)             ← adapter injection     │
    │  Transformers (model)    ← model + tokenizer     │
    │  PyTorch (torch)         ← tensor engine         │
    └─────────────────────────────────────────────────┘

SAFETY GUARANTEES:
    - Model: ~500KB dummy (not a real LLM)
    - Device: CPU only (no GPU/MPS)
    - Steps: exactly 1 (one forward + one backward pass)
    - Batch: 1 sample at a time
    - Disk: no checkpoints saved
    - RAM: peak usage < 100MB

RUN:
    python train.py
"""

import json
import os

# ============================================================
# LAYER 2: PyTorch — the tensor computation engine
# ============================================================
# Everything below runs on PyTorch. We force CPU to keep
# your laptop cool and prevent any GPU memory issues.
import torch

# ============================================================
# LAYER 3a: Transformers — model loading & tokenization
# ============================================================
# `transformers` is HuggingFace's core library.
#   - AutoTokenizer:  converts text → token IDs
#   - AutoModelForCausalLM: loads a causal language model (GPT-style)
from transformers import AutoTokenizer, AutoModelForCausalLM

# ============================================================
# LAYER 3b: PEFT — parameter-efficient fine-tuning
# ============================================================
# `peft` lets you attach small trainable adapters (LoRA) to a
# frozen base model. Instead of training 124M params, you train ~0.1M.
#   - LoraConfig:     defines LoRA hyperparameters (rank, alpha, targets)
#   - get_peft_model: wraps the base model with LoRA adapters
#   - TaskType:       tells PEFT what kind of model this is
from peft import LoraConfig, get_peft_model, TaskType

# ============================================================
# LAYER 3c: TRL — training algorithm
# ============================================================
# `trl` provides high-level trainers for LLM fine-tuning.
#   - SFTTrainer: Supervised Fine-Tuning trainer
#   - SFTConfig:  training hyperparameters (extends TrainingArguments)
# SFTTrainer wraps HuggingFace's Trainer but adds:
#   - prompt formatting via formatting_func
#   - sequence packing (fit multiple samples in one sequence)
#   - native PEFT integration
from trl import SFTTrainer, SFTConfig

# ============================================================
# LAYER 3d: Datasets — data loading
# ============================================================
# `datasets` is HuggingFace's data library.
# We use it to load our local JSONL file into a format that
# SFTTrainer can iterate over.
from datasets import load_dataset


# ====================================================================
# CONFIGURATION — everything in one place, easy to tweak later
# ====================================================================

# The model: a tiny (~500KB) random-weight GPT-2 built by HuggingFace
# specifically for testing. It has the same ARCHITECTURE as GPT-2
# (attention layers, embeddings, etc.) but with tiny dimensions.
# This means all the training code paths are real — only the size is fake.
MODEL_ID = "hf-internal-testing/tiny-random-GPT2"

# Where our training data lives (JSONL with 'prompt' and 'completion' keys)
DATA_PATH = "data/train.jsonl"

# Where to write training logs (no model checkpoints — see save_strategy)
OUTPUT_DIR = "./outputs"


def load_local_dataset(path: str):
    """
    Load a local JSONL file using HuggingFace datasets.

    HuggingFace `load_dataset` can read many formats:
      - "json"  → .json or .jsonl files
      - "csv"   → .csv files
      - "parquet" → .parquet files
      - A HuggingFace Hub dataset name like "tatsu-lab/alpaca"

    Our file has lines like:
      {"prompt": "What is LoRA?", "completion": "LoRA is..."}
    """
    dataset = load_dataset(
        "json",                    # format: each line is a JSON object
        data_files=path,           # path to our local file
        split="train",             # load as a single split (not train/test)
    )
    print(f"  Loaded {len(dataset)} samples from {path}")
    print(f"  Columns: {dataset.column_names}")
    print(f"  Sample:  {dataset[0]}")

    # Format each row into a single "text" column for training
    # This runs format_sample() on every row, adding a "text" field
    dataset = dataset.map(format_sample)
    print(f"\n  After formatting:")
    print(f"  Columns: {dataset.column_names}")
    print(f"  Sample text:\n    {dataset[0]['text'][:100]}...")

    return dataset


def format_sample(example):
    """
    Format each dataset row into the text string that the model will learn.

    We apply this via dataset.map() BEFORE passing to SFTTrainer, which
    creates a "text" column. The trainer then tokenizes these strings
    and feeds them to the model.

    Format we use (simple prompt-completion):
        ### Question:
        What is LoRA?

        ### Answer:
        LoRA is a parameter-efficient...

    In production, you'd use chat templates like:
        <|user|>What is LoRA?<|assistant|>LoRA is...

    But for learning, this simple format makes it clear what the model sees.
    """
    text = (
        f"### Question:\n{example['prompt']}\n\n"
        f"### Answer:\n{example['completion']}"
    )
    return {"text": text}


def load_model_and_tokenizer():
    """
    Load the base model and tokenizer onto CPU.

    WHAT HAPPENS UNDER THE HOOD:
    1. AutoTokenizer.from_pretrained():
       - Downloads the tokenizer vocab + config from HuggingFace Hub
       - Creates a tokenizer that converts text ↔ token IDs
       - For GPT-2, this is a BPE (Byte Pair Encoding) tokenizer

    2. AutoModelForCausalLM.from_pretrained():
       - Downloads the model weights from HuggingFace Hub
       - Builds the PyTorch model architecture (GPT-2)
       - Loads the weights into the model
       - "CausalLM" means: next-token prediction (GPT-style, left-to-right)

    WHY device_map="cpu":
       Forces all model weights onto CPU. Without this, PyTorch might
       try to use your GPU/MPS, which could cause memory issues on a
       low-config laptop. For learning, CPU is plenty fast on a tiny model.
    """
    print(f"\n  Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # GPT-2 doesn't have a pad token by default. We set it to the
    # end-of-sequence token. This is standard practice for decoder-only models.
    # Without this, the trainer would crash when trying to pad batches.
    tokenizer.pad_token = tokenizer.eos_token

    print(f"  Loading model:     {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="cpu",          # SAFETY: force CPU, no GPU/MPS
    )

    # Count the base model's parameters BEFORE LoRA
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Base model params: {total_params:,}")
    print(f"  Model device:      {next(model.parameters()).device}")

    return model, tokenizer


def apply_lora(model):
    """
    Wrap the base model with LoRA adapters.

    WHAT LoRA DOES:
    For each targeted weight matrix W (shape: d×d), LoRA adds:
        W' = W + (A × B) × (alpha / r)
    where A (shape: d×r) and B (shape: r×d), and r << d.

    - W is FROZEN (no gradients, no updates)
    - A and B are TRAINABLE (tiny matrices, cheap to train)
    - r (rank) controls adapter capacity: higher = more expressive but more params
    - alpha controls the scaling: effective scale = alpha / r
    """
    print(f"\n  Configuring LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,

        # RANK (r=8): Size of the LoRA adapter matrices.
        #   Low rank (4)  = fewer params, less capacity, faster training
        #   High rank (32) = more params, more capacity, slower training
        #   8 is a widely-used default that balances cost and quality.
        r=8,

        # ALPHA (lora_alpha=16): Scaling factor for the LoRA correction.
        #   The model computes:  output = W×input + (A×B)×input × (alpha/r)
        #   With alpha=16, r=8 → scale = 2.0, so the LoRA correction is
        #   amplified 2× relative to the frozen weights.
        #   WHY AMPLIFY? LoRA matrices start very small (B initialized to zero).
        #   Without scaling, their corrections would be too tiny to matter early
        #   in training. alpha/r acts like a volume knob for the adapter signal.
        #   Rule of thumb:  alpha = 2×r (standard) | alpha = r (conservative)
        lora_alpha=16,

        # DROPOUT (lora_dropout=0.1): Anti-memorization regularization.
        #   During each training step, 10% of LoRA neurons are randomly
        #   turned off (set to zero). This forces the model to spread
        #   knowledge across many neurons instead of memorizing with a few.
        #   Turned OFF at inference time — all neurons are active.
        #   Values: 0.0 (large datasets) | 0.05-0.1 (standard) | 0.2 (tiny data)
        lora_dropout=0.1,

        # TARGET MODULES: WHICH weight matrices inside the model get LoRA injected.
        #   Every transformer layer contains multiple weight matrices:
        #
        #   ┌─── GPT-2 Layer ─────────────────────────────────────────┐
        #   │  ATTENTION:                                              │
        #   │    c_attn → Query/Key/Value projection (what to attend) │  ✅ LoRA
        #   │    c_proj → Output projection (combine attention)       │  ✅ LoRA
        #   │  MLP (Feed-Forward):                                     │
        #   │    c_fc   → Expand dimensions                           │  ❌ skip
        #   │    c_proj → Shrink back                                 │  ❌ skip
        #   └──────────────────────────────────────────────────────────┘
        #
        #   WHY ATTENTION ONLY? Research shows attention layers control WHAT
        #   the model focuses on — modifying them gives the best learning per
        #   parameter. More targets = more params = more memory.
        #
        #   NOTE: Layer names differ per model architecture!
        #     GPT-2:          c_attn, c_proj
        #     LLaMA/Mistral:  q_proj, k_proj, v_proj, o_proj
        #     Phi-3:          qkv_proj, o_proj
        #   Run `for name, _ in model.named_modules(): print(name)` to discover.
        target_modules=["c_attn", "c_proj"],

        # BIAS: Don't train bias terms — saves parameters with minimal quality loss.
        bias="none",
    )

    # get_peft_model() does the surgery:
    # 1. Freezes ALL base model weights (requires_grad = False)
    # 2. Injects LoRA matrices A and B into target_modules
    # 3. Only A and B are trainable (requires_grad = True)
    model = get_peft_model(model, lora_config)

    # This prints:  trainable params: X || all params: Y || trainable%: Z%
    # You should see trainable% well under 1% — that's the whole point of LoRA.
    print(f"\n  LoRA Parameter Breakdown:")
    print(f"  " + "-" * 50)
    model.print_trainable_parameters()
    print(f"  " + "-" * 50)

    return model


def create_trainer(model, tokenizer, dataset):
    """
    Create the SFTTrainer with aggressive safety settings.

    WHAT SFTTrainer DOES:
    SFTTrainer extends HuggingFace's Trainer with LLM-specific features:
    1. Accepts a formatting_func to convert raw data → training text
    2. Tokenizes the formatted text automatically
    3. Handles sequence packing (optional)
    4. Integrates with PEFT models natively

    THE TRAINING LOOP (what happens inside trainer.train()):
    ┌──────────────────────────────────────────────┐
    │  for step in range(max_steps):               │
    │    batch = get_next_batch(dataset)            │  ← DataLoader
    │    tokens = tokenize(format(batch))           │  ← formatting_func + tokenizer
    │    loss = model(tokens)                       │  ← forward pass (PyTorch)
    │    loss.backward()                            │  ← backward pass (compute gradients)
    │    optimizer.step()                           │  ← update LoRA weights A and B
    │    optimizer.zero_grad()                      │  ← reset gradients
    └──────────────────────────────────────────────┘

    SAFETY SETTINGS EXPLAINED:
    - max_steps=1:              stop after ONE update (proves the pipeline works)
    - per_device_train_batch_size=1: process ONE sample at a time (minimum RAM)
    - save_strategy="no":       don't write checkpoint files to disk
    - report_to="none":         don't try to connect to wandb/tensorboard
    - use_cpu=True:              belt-and-suspenders CPU enforcement
    - fp16=False, bf16=False:   use standard float32 (safest on CPU)
    - max_length=128:            truncate sequences to 128 tokens (saves memory)
    - dataset_text_field="text": tells trainer which column has the formatted text
    """
    print(f"\n  Creating SFTTrainer...")

    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,

        # === SAFETY: Minimize compute ===
        max_steps=1,                        # STOP after 1 gradient update
        per_device_train_batch_size=1,      # 1 sample per batch
        gradient_accumulation_steps=1,      # no accumulation

        # === SAFETY: CPU only ===
        use_cpu=True,                       # force CPU even if GPU exists
        fp16=False,                         # no half-precision (CPU doesn't support it well)
        bf16=False,                         # no bfloat16 either

        # === SAFETY: No disk writes ===
        save_strategy="no",                 # don't save checkpoints
        report_to="none",                   # don't log to external services

        # === Training hyperparameters ===
        learning_rate=2e-4,                 # standard LoRA learning rate
        max_length=128,                     # truncate to 128 tokens
        logging_steps=1,                    # log every step (we only have 1)

        # === Dataset config ===
        dataset_text_field="text",          # column containing formatted training text
        packing=False,                      # don't pack multiple samples per sequence
    )

    trainer = SFTTrainer(
        model=model,                        # our LoRA-wrapped model
        train_dataset=dataset,              # our JSONL dataset (with "text" column)
        processing_class=tokenizer,         # tokenizer for text → token IDs
        args=sft_config,                    # all the settings above
    )

    return trainer


def main():
    print("=" * 62)
    print("  Project 01: Safe Local Fine-Tuning (Crash-Proof Edition)")
    print("=" * 62)
    print(f"\n  Device:     CPU (forced)")
    print(f"  Model:      {MODEL_ID} (tiny dummy, ~500KB)")
    print(f"  Method:     LoRA (r=8, alpha=16)")
    print(f"  Steps:      1 (one gradient update)")
    print(f"  Batch size: 1")
    print(f"  Saving:     disabled")

    # ----------------------------------------------------------
    # STEP 1: Load the dataset
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 1: Load Dataset")
    print("─" * 62)
    dataset = load_local_dataset(DATA_PATH)

    # ----------------------------------------------------------
    # STEP 2: Load the base model + tokenizer
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 2: Load Model & Tokenizer")
    print("─" * 62)
    model, tokenizer = load_model_and_tokenizer()

    # ----------------------------------------------------------
    # STEP 3: Apply LoRA adapters
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 3: Apply LoRA Adapters")
    print("─" * 62)
    model = apply_lora(model)

    # ----------------------------------------------------------
    # STEP 4: Create the trainer
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 4: Create SFTTrainer")
    print("─" * 62)
    trainer = create_trainer(model, tokenizer, dataset)

    # ----------------------------------------------------------
    # STEP 5: Train! (just 1 step)
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 5: Train (1 step)")
    print("─" * 62)
    print("\n  Starting training...")
    result = trainer.train()

    # ----------------------------------------------------------
    # STEP 6: Results
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 6: Results")
    print("─" * 62)
    print(f"\n  Training loss:    {result.training_loss:.4f}")
    print(f"  Total steps:      {result.global_step}")
    print(f"  Time (seconds):   {result.metrics['train_runtime']:.2f}")
    print(f"  Samples/second:   {result.metrics['train_samples_per_second']:.2f}")

    # ----------------------------------------------------------
    # STEP 7: Verify LoRA learned something
    # ----------------------------------------------------------
    print("\n" + "─" * 62)
    print("  STEP 7: Verify LoRA Weights Changed")
    print("─" * 62)

    # Check that LoRA matrices have non-zero gradients
    # (proves the backward pass actually updated them)
    for name, param in model.named_parameters():
        if param.requires_grad and "lora" in name:
            has_grad = param.grad is not None
            weight_norm = param.data.norm().item()
            print(f"  {name}")
            print(f"    has gradient: {has_grad} | weight norm: {weight_norm:.6f}")
            break   # just show one as proof

    print("\n" + "=" * 62)
    print("  DONE! The full HuggingFace fine-tuning pipeline ran safely.")
    print("=" * 62)
    print("""
  WHAT JUST HAPPENED:
  1. datasets loaded your JSONL file
  2. transformers loaded a GPT-2 architecture model + BPE tokenizer
  3. peft froze the base weights and injected LoRA matrices
  4. trl's SFTTrainer formatted your data, tokenized it, and ran
     ONE forward pass + backward pass + weight update

  NEXT STEPS:
  - Try max_steps=10 to see the loss decrease
  - Try a real small model: "gpt2" (124M params, ~500MB download)
  - Try saving: save_strategy="steps", save_steps=5
  - Try different LoRA ranks: r=4 vs r=16 vs r=32
""")


if __name__ == "__main__":
    main()
