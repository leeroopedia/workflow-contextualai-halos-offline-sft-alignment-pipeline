# HALOs Offline SFT + Alignment Pipeline

> Train an aligned language model from a pretrained base using supervised fine-tuning followed by preference optimization (DPO, KTO, GRPO, and more).

## Overview

### What is this?

This pipeline takes a pretrained language model and transforms it into an instruction-following, preference-aligned model through two training stages. First, supervised fine-tuning (SFT) teaches the model to follow instructions. Then, a preference alignment stage optimizes the model toward human-preferred behaviors using feedback data.

### Why use this?

Pretrained language models can generate text but don't reliably follow instructions or produce responses that match human preferences. Manually tuning model behavior is impractical at scale. This pipeline automates the standard two-stage alignment process used by most modern LLM providers, supporting 8 different alignment algorithms so you can choose the right one for your data and requirements.

### When to use this?

Use this pipeline when you:
- Have a pretrained base model (e.g., Llama-3, Mistral, Gemma, Qwen) and want to create an instruction-following assistant
- Have static preference data (pairwise comparisons or binary feedback) and want offline alignment
- Want to compare different alignment methods (DPO vs KTO vs GRPO, etc.) on the same data
- Need reproducible training with Hydra-based configuration management

**Example use cases:**
- Fine-tune Llama-3-8B on UltraFeedback and align with DPO for a general-purpose assistant
- Align a domain-specific model with KTO using binary feedback from human annotators
- Compare alignment methods (DPO, KTO, SimPO, GRPO) on the same preference dataset to find the best approach

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 12.1+ compatible GPU(s) with at least 40GB VRAM (A100 recommended)
- conda (for environment setup)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-contextualai-halos-offline-sft-alignment-pipeline.git
cd workflow-contextualai-halos-offline-sft-alignment-pipeline
pip install -r requirements.txt
```

Or use the full environment setup script:

```bash
bash scripts/install.sh
conda activate halos
```

### Basic Usage

**Run the full pipeline (SFT + alignment) with one command:**

```bash
python scripts/run_pipeline.py \
    --model_name meta-llama/Meta-Llama-3-8B \
    --model_arch llama \
    --train_datasets ultrabin \
    --test_datasets ultrabin \
    --alignment_method dpo \
    --exp_prefix llama3
```

**Or run each stage individually:**

```bash
# Stage 1: Supervised Fine-Tuning
python scripts/train.py \
    loss=sft model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    train_datasets=[ultrabin] test_datasets=[ultrabin] \
    exp_name=llama3_sft

# Stage 2: DPO Alignment
python scripts/train.py \
    loss=dpo model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    model.load_from=outputs/llama3_sft/FINAL \
    train_datasets=[ultrabin] test_datasets=[ultrabin] \
    exp_name=llama3_dpo
```

---

## Project Structure

```
workflow-contextualai-halos-offline-sft-alignment-pipeline/
├── README.md
├── requirements.txt
├── config/
│   ├── config.yaml              # Main Hydra configuration
│   ├── template.jinja           # ChatML conversation template
│   ├── loss/                    # Loss-specific configs (one per method)
│   │   ├── sft.yaml             # Supervised fine-tuning
│   │   ├── dpo.yaml             # Direct Preference Optimization
│   │   ├── kto.yaml             # Kahneman-Tversky Optimization
│   │   ├── grpo.yaml            # Group Relative Policy Optimization
│   │   ├── cdpo.yaml            # Conservative DPO
│   │   ├── ipo.yaml             # Identity Preference Optimization
│   │   ├── simpo.yaml           # Simple Preference Optimization
│   │   └── slic.yaml            # Sequence Likelihood Calibration
│   ├── model/                   # Model architecture configs
│   │   ├── base_model.yaml      # Base config (inherited by all)
│   │   ├── llama.yaml
│   │   ├── mistral.yaml
│   │   ├── gemma.yaml
│   │   └── qwen.yaml
│   └── experiments/             # Example experiment configs
│       └── llama3_sft_then_dpo.yaml
├── src/
│   ├── __init__.py
│   ├── data/                    # Data loading and preprocessing
│   │   ├── __init__.py
│   │   ├── dataset.py           # Example and Dataset classes
│   │   └── loaders.py           # Dataset-specific loading functions
│   ├── models/                  # Model wrappers
│   │   ├── __init__.py
│   │   ├── reference.py         # Reference model with logprob caching
│   │   └── reward.py            # Bradley-Terry reward model
│   ├── training/                # Training loop and losses
│   │   ├── __init__.py
│   │   ├── trainers.py          # All trainer classes (SFT, DPO, KTO, etc.)
│   │   └── dataloader.py        # DataLoaders for different training modes
│   └── utils/                   # Shared utilities
│       ├── __init__.py
│       └── helpers.py           # Distributed ops, tensor utils, LoRA merge
├── scripts/
│   ├── train.py                 # Main training entry point (Hydra)
│   ├── run_pipeline.py          # End-to-end pipeline runner
│   └── install.sh               # Environment setup
├── examples/
│   ├── binary_feedback_sample.json    # Example binary feedback format
│   └── pairwise_feedback_sample.json  # Example pairwise feedback format
└── tests/
    └── test_data.py             # Unit tests for data loading
```

**Why this structure?** This follows ML training conventions: `config/` for Hydra-managed hyperparameters (composable via CLI overrides), `src/` for importable library code separated by concern (data, models, training, utils), and `scripts/` for runnable entry points. The loss configs in `config/loss/` enable switching alignment methods with a single CLI parameter (`loss=dpo` → `loss=kto`), which is central to the HALOs workflow.

---

## Configuration

Training is configured via [Hydra](https://hydra.cc/), a hierarchical configuration framework. The config is composed from three sources:

1. **`config/config.yaml`** — Global settings (LR, epochs, batch size, WandB)
2. **`config/loss/{method}.yaml`** — Loss-specific settings (beta, trainer class)
3. **`config/model/{arch}.yaml`** — Model-specific settings (FSDP block name, attention)

Override any parameter from the command line:

```bash
python scripts/train.py loss=dpo model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    lr=1e-6 loss.beta=0.5 model.batch_size=16 \
    train_datasets=[ultrabin,hh] test_datasets=[ultrabin] \
    exp_name=my_experiment
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `loss` | Alignment method: `sft`, `dpo`, `kto`, `grpo`, `cdpo`, `ipo`, `simpo`, `slic` | `sft` |
| `model` | Architecture: `llama`, `mistral`, `gemma`, `qwen` | — |
| `model.name_or_path` | HuggingFace model ID or local path | — |
| `model.load_from` | Path to SFT checkpoint (for alignment stage) | `null` |
| `train_datasets` | List of dataset names or JSON file paths | — |
| `test_datasets` | List of eval dataset names | — |
| `lr` | Learning rate | `5e-6` |
| `n_epochs` | Number of training epochs | `1` |
| `model.batch_size` | Effective batch size per device | `32` |
| `model.max_length` | Maximum sequence length (prompt + response) | `1250` |
| `model.use_peft` | Enable LoRA (parameter-efficient fine-tuning) | `false` |
| `loss.beta` | KL penalty weight (for DPO, KTO, GRPO, etc.) | `0.1` |
| `cache_reference_logprobs` | Precompute reference logprobs to save GPU memory | `false` |

### Supported Alignment Methods

| Method | Config | Data Type | Reference Model | Description |
|--------|--------|-----------|----------------|-------------|
| **DPO** | `loss=dpo` | Pairwise | Yes | Standard preference optimization via log-sigmoid loss |
| **KTO** | `loss=kto` | Binary | Yes | Prospect-theoretic optimization; works with thumbs up/down |
| **GRPO** | `loss=grpo` | Grouped | Yes | Group-relative advantages with clipped ratios |
| **CDPO** | `loss=cdpo` | Pairwise | Yes | DPO with label noise robustness |
| **IPO** | `loss=ipo` | Pairwise | Yes | Squared loss variant; avoids log-sigmoid saturation |
| **SimPO** | `loss=simpo` | Pairwise | No | No reference model needed; uses implicit baseline |
| **SLiC** | `loss=slic` | Pairwise | No | Hinge-based calibration with NLL regularization |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare your data

Use built-in datasets or provide custom JSON files:

**Built-in datasets** (loaded from HuggingFace Hub):
- `ultrabin` — UltraFeedback binarized (general instruction following)
- `ultrachat` — UltraChat 200k (SFT only)
- `hh` — Anthropic Helpful-Harmless
- `shp` — Stanford Human Preferences
- `oasst` — Open Assistant
- `ultrafeedback_armorm` — UltraFeedback with ArmoRM scores
- `safe_rlhf` — PKU SafeRLHF (safety alignment)

**Custom datasets** — provide a JSON file path:

For binary feedback (KTO):
```json
[
  {
    "prompt": [{"role": "user", "content": "Your question"}],
    "output": [{"role": "assistant", "content": "Model response"}],
    "label": 1,
    "type": "binary_feedback",
    "split": "train"
  }
]
```

For pairwise feedback (DPO, CDPO, IPO, SimPO, SLiC):
```json
[
  {
    "prompt": [{"role": "user", "content": "Your question"}],
    "output_A": [{"role": "assistant", "content": "Better response"}],
    "output_B": [{"role": "assistant", "content": "Worse response"}],
    "label": 0,
    "type": "pairwise_feedback",
    "split": "train"
  }
]
```

See `examples/` for complete sample files.

#### 2. Run SFT

```bash
python scripts/train.py \
    loss=sft model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    train_datasets=[ultrabin] test_datasets=[ultrabin] \
    exp_name=llama3_sft \
    lr=5e-6 n_epochs=1 model.batch_size=32
```

The SFT model is saved to `outputs/llama3_sft/FINAL/`.

#### 3. Run alignment

```bash
# DPO (pairwise preferences)
python scripts/train.py \
    loss=dpo model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    model.load_from=outputs/llama3_sft/FINAL \
    train_datasets=[ultrabin] test_datasets=[ultrabin] \
    exp_name=llama3_dpo \
    loss.beta=0.1 lr=5e-7

# KTO (binary feedback)
python scripts/train.py \
    loss=kto model=llama \
    model.name_or_path=meta-llama/Meta-Llama-3-8B \
    model.load_from=outputs/llama3_sft/FINAL \
    train_datasets=[path/to/binary_feedback.json] \
    test_datasets=[ultrabin] \
    exp_name=llama3_kto
```

The aligned model is saved to `outputs/{exp_name}/FINAL/`.

#### 4. Use the trained model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("outputs/llama3_dpo/FINAL")
tokenizer = AutoTokenizer.from_pretrained("outputs/llama3_dpo/FINAL")

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]
inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
outputs = model.generate(inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Advanced Options

**LoRA (parameter-efficient training):**
```bash
python scripts/train.py ... model.use_peft=true model.peft.lora_r=64 model.peft.lora_alpha=256
```

**Cache reference logprobs (save GPU memory during alignment):**
```bash
python scripts/train.py ... cache_reference_logprobs=true
```

**Multi-GPU training with Accelerate:**
```bash
accelerate launch --num_processes 4 scripts/train.py ...
```

**Disable WandB:**
```bash
python scripts/train.py ... wandb.enabled=false
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Key patterns:
- Hydra for configuration composition
- HuggingFace Accelerate for distributed training
- Trainer classes with a shared `BasicTrainer` base

---

## References

- [HALOs Repository (ContextualAI)](https://github.com/ContextualAI/HALOs) — Original implementation
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306) — KTO paper
- [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290) — DPO paper
- [Hydra Configuration Framework](https://hydra.cc/) — Config management
- [HuggingFace Accelerate](https://huggingface.co/docs/accelerate/) — Distributed training

---

## License

This project is based on the [HALOs](https://github.com/ContextualAI/HALOs) framework by Contextual AI. Please refer to the original repository for license terms.
