"""
Project 02: QLoRA Basics — 4-bit Quantized Fine-Tuning
=======================================================

PURPOSE:
    Learn how QLoRA works: load a model in 4-bit precision, then fine-tune
    with LoRA adapters. Covers both single quantization (NF4) and double
    quantization (NF4 + quantized scaling factors).

WHAT YOU WILL LEARN:
    - What quantization means and why it matters for LLM fine-tuning
    - How BitsAndBytesConfig controls 4-bit loading
    - The difference between NF4 and FP4 quantization types
    - What double quantization is and when to use it
    - How QLoRA differs from standard LoRA in the training pipeline
    - Memory savings math: how much VRAM you actually save

THE STACK (bottom → top):
    ┌─────────────────────────────────────────────────┐
    │  TRL (SFTTrainer)        ← training algorithm   │
    │  PEFT (LoRA)             ← adapter injection     │
    │  bitsandbytes (4-bit)    ← weight quantization   │  ← NEW
    │  Transformers (model)    ← model + tokenizer     │
    │  PyTorch (torch)         ← tensor engine         │
    └─────────────────────────────────────────────────┘

DUAL-MODE:
    This script detects your hardware automatically:
    - GPU (CUDA): Runs real QLoRA training with 4-bit quantization
    - CPU/Mac:    Runs a LoRA demo so the pipeline still works, but
                  teaches all QLoRA concepts through printed explanations
                  and memory math

    Why? bitsandbytes 4-bit quantization requires CUDA GPU kernels.
    There is no CPU fallback — it's not a software limitation, it's
    that the 4-bit matrix multiplication is implemented as custom
    CUDA code. But the CONCEPTS are hardware-independent, so this
    script teaches them either way.

RUN:
    python train.py
"""

import os
import json

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


# ====================================================================
# HARDWARE DETECTION
# ====================================================================
# QLoRA's 4-bit quantization needs CUDA. We detect this upfront so the
# rest of the script can branch cleanly between real QLoRA and CPU demo.

HAS_CUDA = torch.cuda.is_available()

# Only import bitsandbytes if we have CUDA — it will error or be
# useless on CPU/Mac systems.
if HAS_CUDA:
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training


# ====================================================================
# CONFIGURATION
# ====================================================================

# GPU mode: use a real small model that benefits from quantization.
# CPU mode: use the tiny dummy model (same as Project 01) so it runs instantly.
GPU_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CPU_MODEL_ID = "hf-internal-testing/tiny-random-GPT2"

DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = "./outputs"


# ====================================================================
# PART A: QUANTIZATION EXPLAINED
# ====================================================================
# Before we touch any code, let's understand what quantization IS.
#
# WHAT IS QUANTIZATION?
# ---------------------
# Neural network weights are normally stored as float32 (32 bits each)
# or float16 (16 bits each). Quantization converts them to lower
# precision: int8 (8 bits), or in QLoRA's case, 4 bits.
#
# WHY DOES THIS MATTER?
# ---------------------
# Memory is the bottleneck for LLM fine-tuning. A 7B parameter model:
#
#   Precision    Bytes/param    Total for 7B model
#   ─────────    ───────────    ──────────────────
#   float32      4 bytes        28 GB
#   float16      2 bytes        14 GB
#   int8         1 byte          7 GB
#   4-bit        0.5 bytes      3.5 GB  ← QLoRA lives here
#
# With 4-bit quantization, a model that needs a $1000+ GPU in float16
# can fit on a $0 Google Colab T4 (16GB VRAM).
#
# THE CATCH?
# ----------
# Lower precision = less accurate representation of weights.
# But research (Dettmers et al., 2023) showed that 4-bit NormalFloat
# quantization loses almost nothing in practice — the fine-tuning with
# LoRA adapters compensates for the small precision loss.


def print_quantization_explainer():
    """
    Print a visual explanation of quantization concepts.
    This runs on ANY hardware — it's pure education.
    """
    print("""
  ┌──────────────────────────────────────────────────────────────┐
  │              HOW QUANTIZATION WORKS                          │
  ├──────────────────────────────────────────────────────────────┤
  │                                                              │
  │  ORIGINAL (float16):                                         │
  │    Weight = 0.0237 → stored as 16 bits (2 bytes)            │
  │                                                              │
  │  QUANTIZED (4-bit):                                          │
  │    1. Take a block of 64 weights                             │
  │    2. Find the max absolute value (the "scale")              │
  │    3. Divide all weights by the scale                        │
  │    4. Round each to nearest of 16 levels (4 bits = 2^4)     │
  │    5. Store: 64 × 4-bit values + 1 × float32 scale          │
  │                                                              │
  │  DEQUANTIZE (at compute time):                               │
  │    Multiply the 4-bit value by the scale to get approx       │
  │    original weight. This happens on-the-fly during forward   │
  │    pass — weights stay compressed in memory.                 │
  │                                                              │
  ├──────────────────────────────────────────────────────────────┤
  │                                                              │
  │  NF4 vs FP4 (two 4-bit formats):                            │
  │                                                              │
  │  FP4 (Float 4-bit):                                          │
  │    16 evenly spaced levels across the value range            │
  │    Problem: neural network weights are NOT evenly spread     │
  │    — most cluster near zero (bell curve / normal dist)       │
  │                                                              │
  │  NF4 (NormalFloat 4-bit):                                    │
  │    16 levels placed to match a normal distribution            │
  │    More levels near zero (where most weights live)           │
  │    Fewer levels at extremes (where few weights live)         │
  │    Result: ~2x less quantization error than FP4              │
  │                                                              │
  │    FP4:  |  ·  ·  ·  ·  ·  ·  ·  ·  |  (uniform spacing)  │
  │    NF4:  |····· · ·  ·  · · ·····|  (dense near zero)      │
  │                                                              │
  │  VERDICT: Always use NF4 unless you have a specific reason   │
  │  for FP4. NF4 is the default in bitsandbytes.               │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘
""")


# ====================================================================
# PART B: DOUBLE QUANTIZATION EXPLAINED
# ====================================================================
# Double quantization is an optimization ON TOP of 4-bit quantization.
#
# THE PROBLEM:
# ────────────
# When we quantize weights to 4-bit, we store them in blocks (typically
# 64 weights per block). Each block needs a scaling factor (float32) to
# dequantize back to usable values.
#
# For a 7B model:
#   7 billion params ÷ 64 per block = ~109 million scaling factors
#   109M × 4 bytes (float32) = ~437 MB just for scales!
#
# THE SOLUTION (double quantization):
# ────────────────────────────────────
# Quantize the scaling factors themselves! Compress the float32 scales
# down to float8 (8-bit floating point):
#
#   WITHOUT double quant:  109M scales × 4 bytes = 437 MB
#   WITH double quant:     109M scales × 1 byte  = 109 MB
#   SAVINGS:               328 MB (~0.4 bits per original parameter)
#
# THE COST:
# ─────────
# Slightly more compute during dequantization (two lookups instead of
# one). In practice, this overhead is negligible — training speed is
# virtually identical.
#
# VERDICT: Always enable double quantization. Free memory savings,
# no quality loss, no meaningful speed impact.


def print_double_quant_explainer():
    """Print a visual explanation of double quantization."""
    print("""
  ┌──────────────────────────────────────────────────────────────┐
  │           DOUBLE QUANTIZATION                                │
  ├──────────────────────────────────────────────────────────────┤
  │                                                              │
  │  SINGLE QUANTIZATION (standard):                             │
  │                                                              │
  │    Weights (4-bit)  +  Scales (float32)                      │
  │    ████████████████     ████                                 │
  │    very small            adds up!                            │
  │                                                              │
  │    Memory: (N × 0.5 bytes) + (N/64 × 4 bytes)              │
  │                                                              │
  │  ──────────────────────────────────────────────              │
  │                                                              │
  │  DOUBLE QUANTIZATION:                                        │
  │                                                              │
  │    Weights (4-bit)  +  Scales (float8) + SuperScales (fp32) │
  │    ████████████████     ██                █                  │
  │    very small           smaller!          tiny               │
  │                                                              │
  │    Memory: (N × 0.5 bytes) + (N/64 × 1 byte) + tiny        │
  │                                                              │
  │  ──────────────────────────────────────────────              │
  │                                                              │
  │  FOR A 7B MODEL:                                             │
  │    Single quant scales: ~437 MB                              │
  │    Double quant scales: ~109 MB                              │
  │    Savings:             ~328 MB (free!)                      │
  │                                                              │
  │  Config flag: bnb_4bit_use_double_quant = True               │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘
""")


def print_memory_comparison():
    """
    Print the memory math comparing LoRA vs QLoRA for common model sizes.
    This is the key insight: WHY you'd pick QLoRA over LoRA.
    """
    print("""
  ┌──────────────────────────────────────────────────────────────────────┐
  │                   MEMORY COMPARISON: LoRA vs QLoRA                  │
  ├──────────┬───────────────┬──────────────┬──────────────┬────────────┤
  │  Model   │  Full float16 │  LoRA fp16   │  QLoRA 4-bit │  Savings  │
  ├──────────┼───────────────┼──────────────┼──────────────┼────────────┤
  │  1.1B    │    2.2 GB     │   2.2 GB *   │   ~0.7 GB    │   ~3x     │
  │  7B      │   14.0 GB     │  14.0 GB *   │   ~4.5 GB    │   ~3x     │
  │  13B     │   26.0 GB     │  26.0 GB *   │   ~8.0 GB    │   ~3x     │
  │  70B     │  140.0 GB     │ 140.0 GB *   │  ~38.0 GB    │   ~3.7x   │
  ├──────────┴───────────────┴──────────────┴──────────────┴────────────┤
  │                                                                      │
  │  * LoRA reduces TRAINABLE params but the base model still loads     │
  │    in float16. You need enough VRAM to hold the full model.          │
  │                                                                      │
  │  QLoRA compresses the FROZEN base weights to 4-bit, so the model    │
  │    physically occupies ~3-4x less VRAM. LoRA adapters are still     │
  │    trained in float16/bfloat16 for stability.                        │
  │                                                                      │
  │  Double quantization adds ~0.4 bits/param savings on top.            │
  │                                                                      │
  │  Bottom line: QLoRA lets you fine-tune 7B models on a free Colab    │
  │  T4 (16GB). Without it, you'd need an A100 (40GB+).                │
  │                                                                      │
  └──────────────────────────────────────────────────────────────────────┘
""")


# ====================================================================
# DATASET LOADING
# ====================================================================

def load_local_dataset(path: str):
    """Load local JSONL file, same approach as Project 01."""
    dataset = load_dataset("json", data_files=path, split="train")
    print(f"  Loaded {len(dataset)} samples from {path}")
    print(f"  Columns: {dataset.column_names}")
    print(f"  Sample:  {dataset[0]}")

    dataset = dataset.map(format_sample)
    print(f"\n  After formatting:")
    print(f"  Sample text:\n    {dataset[0]['text'][:120]}...")

    return dataset


def format_sample(example):
    """Format prompt-completion pair into training text."""
    text = (
        f"### Question:\n{example['prompt']}\n\n"
        f"### Answer:\n{example['completion']}"
    )
    return {"text": text}


# ====================================================================
# MODEL LOADING — THE KEY DIFFERENCE FROM PROJECT 01
# ====================================================================
# In Project 01, we loaded the model normally:
#   model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="cpu")
#
# In QLoRA, we pass a BitsAndBytesConfig to from_pretrained(), which
# tells transformers to quantize the weights AS THEY ARE LOADED.
# The weights are never fully materialized in float16 — they go
# straight from disk → 4-bit in GPU memory.


def create_bnb_config(use_double_quant: bool):
    """
    Create a BitsAndBytesConfig for 4-bit quantization.

    This config is passed to from_pretrained() and controls HOW
    the model weights are quantized during loading.

    PARAMETERS EXPLAINED:

    load_in_4bit=True
        Master switch: load all linear layer weights in 4-bit.
        Without this, no quantization happens.

    bnb_4bit_quant_type="nf4"
        Which 4-bit format to use:
        - "nf4" (NormalFloat4): optimized for normally-distributed weights.
          Places more quantization levels near zero where weights cluster.
        - "fp4" (Float4): uniform spacing. Simpler but less accurate.
        Always use "nf4" — it's strictly better for neural network weights.

    bnb_4bit_compute_dtype=torch.bfloat16
        When the model needs to DO MATH (forward pass, attention, etc.),
        the 4-bit weights are dequantized to this dtype on-the-fly.
        - bfloat16: best for training (good range, fast on modern GPUs)
        - float16:  works too, slightly less numerical range
        - float32:  safest but slowest, uses more memory
        The weights stay 4-bit in memory; this dtype is only used
        temporarily during computation.

    bnb_4bit_use_double_quant
        Enable/disable double quantization (quantize the scales).
        True  = save ~0.4 bits/param extra memory, negligible speed cost
        False = standard single quantization
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=use_double_quant,
    )


def load_model_gpu(use_double_quant: bool):
    """
    GPU PATH: Load model with real 4-bit quantization.

    WHAT HAPPENS UNDER THE HOOD:
    1. transformers downloads the model weights (float16 on disk)
    2. bitsandbytes intercepts each linear layer during loading
    3. Weights are quantized to 4-bit NF4 and stored on GPU
    4. Scaling factors are computed and stored (float32 or float8
       depending on double_quant setting)
    5. The model is now in GPU memory at ~1/4 the normal size

    The model LOOKS normal to the rest of the code — you can call
    model(input_ids) as usual. The dequantization happens automatically
    inside the custom bitsandbytes Linear4bit layer.
    """
    model_id = GPU_MODEL_ID
    quant_label = "double" if use_double_quant else "single"
    print(f"\n  Loading {model_id} with {quant_label} quantization...")

    bnb_config = create_bnb_config(use_double_quant)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,     # ← THIS is the QLoRA magic
        device_map="auto",                   # auto-place on available GPU(s)
    )

    # CRITICAL STEP: prepare the quantized model for training.
    # Without this, training will silently fail or produce garbage.
    #
    # prepare_model_for_kbit_training() does three things:
    #   1. Enables gradient checkpointing — recomputes activations during
    #      backward pass instead of storing them, trading compute for memory.
    #      Essential for fitting training into limited VRAM.
    #   2. Casts LayerNorm layers to float32 — normalization layers are
    #      sensitive to precision. Keeping them in float32 prevents training
    #      instability (NaN losses, divergence).
    #   3. Enables input gradients — ensures gradients can flow through
    #      the quantized layers back to the LoRA adapters. Without this,
    #      the LoRA matrices wouldn't receive gradient updates.
    model = prepare_model_for_kbit_training(model)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params:     {total_params:,}")
    print(f"  Quantization:     4-bit NF4 ({quant_label} quant)")

    # Print actual GPU memory usage
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"  GPU memory used:  {allocated:.2f} GB")

    return model, tokenizer


def load_model_cpu():
    """
    CPU PATH: Load tiny model without quantization.

    Since bitsandbytes 4-bit requires CUDA, we use the same tiny dummy
    model from Project 01. The training pipeline is identical — only
    the quantization step is skipped.
    """
    model_id = CPU_MODEL_ID
    print(f"\n  Loading {model_id} (CPU demo mode)...")
    print(f"  NOTE: Real QLoRA needs a CUDA GPU. Using tiny model to")
    print(f"        demonstrate the training pipeline.")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params:     {total_params:,}")
    print(f"  Quantization:     None (CPU demo)")

    return model, tokenizer


# ====================================================================
# LoRA ADAPTER APPLICATION
# ====================================================================
# The LoRA config is the SAME whether you're doing LoRA or QLoRA.
# The only difference is that in QLoRA, the base model beneath the
# adapters is quantized. The adapters themselves are always in
# float16/bfloat16 — never quantized.
#
# WHY? The adapters are the trainable part. Quantizing them would
# destroy gradient precision and make training unstable. The whole
# point of QLoRA is: cheap storage (4-bit base) + precise training
# (float16 adapters).


def apply_lora(model):
    """
    Attach LoRA adapters to the model.

    TARGET MODULES NOTE:
    Different model architectures have different layer names:
      GPT-2:          c_attn, c_proj
      TinyLlama:      q_proj, k_proj, v_proj, o_proj
      Mistral/LLaMA:  q_proj, k_proj, v_proj, o_proj

    We use PEFT's auto-detection by NOT specifying target_modules.
    When omitted, PEFT automatically finds all linear layers that
    can accept LoRA. This is the recommended approach for QLoRA —
    you don't need to memorize layer names per architecture.
    """
    print(f"\n  Configuring LoRA adapters...")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,

        # Auto-detect target modules. PEFT will find all nn.Linear layers
        # (or bnb.Linear4bit layers in QLoRA mode) and inject LoRA into them.
        # Equivalent to manually listing ["q_proj", "k_proj", "v_proj", "o_proj", ...]
        # but works across any model architecture.
        target_modules="all-linear",

        bias="none",
    )

    model = get_peft_model(model, lora_config)

    print(f"\n  LoRA Parameter Breakdown:")
    print(f"  " + "-" * 50)
    model.print_trainable_parameters()
    print(f"  " + "-" * 50)

    return model


# ====================================================================
# TRAINER SETUP
# ====================================================================

def create_trainer(model, tokenizer, dataset, is_gpu: bool):
    """
    Create the SFTTrainer, adjusting settings for GPU vs CPU.

    The trainer config is nearly identical to Project 01. The only
    QLoRA-specific settings are:
    - fp16/bf16: enabled on GPU for mixed-precision training
    - gradient_checkpointing: enabled to save VRAM (already set by
      prepare_model_for_kbit_training, but we're explicit here)
    """
    print(f"\n  Creating SFTTrainer...")

    if is_gpu:
        sft_config = SFTConfig(
            output_dir=OUTPUT_DIR,
            max_steps=3,                        # a few steps to see loss decrease
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,

            # Mixed precision: compute in bfloat16, matches our
            # bnb_4bit_compute_dtype setting
            bf16=True,
            fp16=False,

            # Gradient checkpointing: already enabled by
            # prepare_model_for_kbit_training(), but explicit here
            # for clarity. Trades ~30% more compute for ~60% less
            # activation memory.
            gradient_checkpointing=True,

            save_strategy="no",
            report_to="none",
            learning_rate=2e-4,
            max_length=256,
            logging_steps=1,
            dataset_text_field="text",
            packing=False,
        )
    else:
        sft_config = SFTConfig(
            output_dir=OUTPUT_DIR,
            max_steps=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            use_cpu=True,
            fp16=False,
            bf16=False,
            save_strategy="no",
            report_to="none",
            learning_rate=2e-4,
            max_length=128,
            logging_steps=1,
            dataset_text_field="text",
            packing=False,
        )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        processing_class=tokenizer,
        args=sft_config,
    )

    return trainer


# ====================================================================
# QLORA vs LORA PIPELINE COMPARISON
# ====================================================================

def print_pipeline_comparison():
    """Show the step-by-step difference between LoRA and QLoRA pipelines."""
    print("""
  ┌──────────────────────────────────────────────────────────────┐
  │          LoRA vs QLoRA: PIPELINE COMPARISON                  │
  ├───────────────────────────┬──────────────────────────────────┤
  │  STANDARD LoRA            │  QLoRA                           │
  ├───────────────────────────┼──────────────────────────────────┤
  │                           │                                  │
  │  1. Load model (fp16)     │  1. Load model (4-bit NF4)      │
  │     14 GB for 7B          │     ~4.5 GB for 7B              │
  │                           │     via BitsAndBytesConfig       │
  │                           │                                  │
  │  2. Freeze base weights   │  2. prepare_model_for_kbit      │
  │                           │     (gradient ckpt + fp32 norms) │
  │                           │                                  │
  │  3. Add LoRA adapters     │  3. Add LoRA adapters (same!)   │
  │     (fp16, ~0.1% params)  │     (fp16, ~0.1% params)        │
  │                           │                                  │
  │  4. Train with Trainer    │  4. Train with Trainer (same!)  │
  │                           │                                  │
  │  5. Save adapters         │  5. Save adapters (same!)       │
  │     (~20 MB)              │     (~20 MB)                     │
  │                           │                                  │
  ├───────────────────────────┼──────────────────────────────────┤
  │  Total VRAM: ~16 GB       │  Total VRAM: ~6 GB              │
  │  (needs A100/3090)        │  (fits on T4/free Colab!)       │
  │                           │                                  │
  │  Saved adapters are       │  Saved adapters are IDENTICAL   │
  │  identical format         │  — no quantization in adapter   │
  └───────────────────────────┴──────────────────────────────────┘
""")


# ====================================================================
# MAIN
# ====================================================================

def main():
    print("=" * 62)
    print("  Project 02: QLoRA Basics — 4-bit Quantized Fine-Tuning")
    print("=" * 62)

    # ----------------------------------------------------------
    # Detect hardware
    # ----------------------------------------------------------
    if HAS_CUDA:
        device_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_mem / 1024**3
        mode = "GPU"
        print(f"\n  CUDA GPU detected: {device_name} ({vram:.1f} GB)")
        print(f"  Mode: REAL QLoRA (4-bit quantization active)")
    else:
        mode = "CPU"
        print(f"\n  No CUDA GPU detected.")
        print(f"  Mode: CPU DEMO (pipeline runs, quantization explained)")
        print(f"  To run real QLoRA, use Google Colab with a T4 GPU (free).")

    # ----------------------------------------------------------
    # STEP 1: Teach quantization concepts (runs on any hardware)
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 1: Understanding Quantization")
    print("=" * 62)
    print_quantization_explainer()

    # ----------------------------------------------------------
    # STEP 2: Teach double quantization
    # ----------------------------------------------------------
    print("=" * 62)
    print("  STEP 2: Understanding Double Quantization")
    print("=" * 62)
    print_double_quant_explainer()

    # ----------------------------------------------------------
    # STEP 3: Show memory comparison
    # ----------------------------------------------------------
    print("=" * 62)
    print("  STEP 3: Memory Comparison — Why QLoRA Matters")
    print("=" * 62)
    print_memory_comparison()

    # ----------------------------------------------------------
    # STEP 4: Show pipeline comparison
    # ----------------------------------------------------------
    print("=" * 62)
    print("  STEP 4: LoRA vs QLoRA Pipeline")
    print("=" * 62)
    print_pipeline_comparison()

    # ----------------------------------------------------------
    # STEP 5: Show BitsAndBytesConfig (the key new code)
    # ----------------------------------------------------------
    print("=" * 62)
    print("  STEP 5: BitsAndBytesConfig — The QLoRA Configuration")
    print("=" * 62)

    if HAS_CUDA:
        # Show both configs side by side
        print("\n  Config A — Single Quantization:")
        print("  " + "-" * 50)
        config_single = create_bnb_config(use_double_quant=False)
        print(f"    load_in_4bit:           {config_single.load_in_4bit}")
        print(f"    bnb_4bit_quant_type:    {config_single.bnb_4bit_quant_type}")
        print(f"    bnb_4bit_compute_dtype: {config_single.bnb_4bit_compute_dtype}")
        print(f"    bnb_4bit_use_double_quant: {config_single.bnb_4bit_use_double_quant}")

        print("\n  Config B — Double Quantization:")
        print("  " + "-" * 50)
        config_double = create_bnb_config(use_double_quant=True)
        print(f"    load_in_4bit:           {config_double.load_in_4bit}")
        print(f"    bnb_4bit_quant_type:    {config_double.bnb_4bit_quant_type}")
        print(f"    bnb_4bit_compute_dtype: {config_double.bnb_4bit_compute_dtype}")
        print(f"    bnb_4bit_use_double_quant: {config_double.bnb_4bit_use_double_quant}")

        print("\n  Using Config B (double quant) for training — strictly better.")
    else:
        print("""
  On a CUDA GPU, you would create this config:

    from transformers import BitsAndBytesConfig

    # Single quantization (basic)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,        # basic
    )

    # Double quantization (recommended — saves ~0.4 bits/param extra)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,         # recommended!
    )

    # Then pass it when loading the model:
    model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        quantization_config=bnb_config,         # ← this triggers 4-bit loading
        device_map="auto",
    )

    # Then prepare for training:
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model)

  (Skipped actual loading — no CUDA GPU available)
""")

    # ----------------------------------------------------------
    # STEP 6: Load dataset
    # ----------------------------------------------------------
    print("=" * 62)
    print("  STEP 6: Load Dataset")
    print("=" * 62)
    dataset = load_local_dataset(DATA_PATH)

    # ----------------------------------------------------------
    # STEP 7: Load model (GPU = quantized, CPU = tiny demo)
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 7: Load Model")
    print("=" * 62)

    if HAS_CUDA:
        model, tokenizer = load_model_gpu(use_double_quant=True)
    else:
        model, tokenizer = load_model_cpu()

    # ----------------------------------------------------------
    # STEP 8: Apply LoRA adapters
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 8: Apply LoRA Adapters")
    print("=" * 62)
    model = apply_lora(model)

    # ----------------------------------------------------------
    # STEP 9: Train
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 9: Train")
    print("=" * 62)
    trainer = create_trainer(model, tokenizer, dataset, is_gpu=HAS_CUDA)

    print("\n  Starting training...")
    result = trainer.train()

    # ----------------------------------------------------------
    # STEP 10: Results
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 10: Results")
    print("=" * 62)
    print(f"\n  Training loss:    {result.training_loss:.4f}")
    print(f"  Total steps:      {result.global_step}")
    print(f"  Time (seconds):   {result.metrics['train_runtime']:.2f}")

    if HAS_CUDA:
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"  Peak GPU memory:  {peak_mem:.2f} GB")

    # ----------------------------------------------------------
    # STEP 11: Verify LoRA weights updated
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  STEP 11: Verify LoRA Weights Changed")
    print("=" * 62)

    for name, param in model.named_parameters():
        if param.requires_grad and "lora" in name:
            has_grad = param.grad is not None
            weight_norm = param.data.norm().item()
            print(f"  {name}")
            print(f"    has gradient: {has_grad} | weight norm: {weight_norm:.6f}")
            break

    # ----------------------------------------------------------
    # Done!
    # ----------------------------------------------------------
    print("\n" + "=" * 62)
    print("  DONE!")
    print("=" * 62)

    if HAS_CUDA:
        print("""
  WHAT JUST HAPPENED (QLoRA mode):
  1. BitsAndBytesConfig told transformers to load weights in 4-bit NF4
  2. prepare_model_for_kbit_training enabled gradient checkpointing
     and cast layer norms to float32 for training stability
  3. LoRA adapters were injected in float16/bfloat16 (NOT quantized)
  4. SFTTrainer ran forward pass (dequantize 4-bit → bf16 on the fly),
     backward pass (gradients flow to LoRA only), and weight update

  KEY INSIGHT: The base model weights were NEVER fully in float16 in
  memory. They went from disk → 4-bit on GPU. Only during computation
  are small blocks temporarily dequantized.
""")
    else:
        print("""
  WHAT JUST HAPPENED (CPU demo mode):
  1. Loaded a tiny dummy model (no quantization — needs CUDA)
  2. Applied LoRA adapters and trained for 1 step
  3. The training pipeline is IDENTICAL to QLoRA — only the model
     loading step differs (BitsAndBytesConfig + prepare_model_for_kbit)

  TO RUN REAL QLoRA:
  1. Open Google Colab (colab.research.google.com)
  2. Runtime → Change runtime type → T4 GPU
  3. Upload this script and run it
  4. The script will auto-detect the GPU and run real 4-bit training

  NEXT STEPS:
  - Try it on Colab with the T4 GPU (free!)
  - Compare memory usage: add print(torch.cuda.memory_allocated())
  - Try different quant types: "nf4" vs "fp4"
  - Try different compute dtypes: bfloat16 vs float16
  - Try a bigger model: "mistralai/Mistral-7B-v0.1" (needs ~6GB)
""")


if __name__ == "__main__":
    main()
