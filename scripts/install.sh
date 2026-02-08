#!/bin/bash
# Environment setup script for HALOs Offline SFT + Alignment Pipeline
#
# Creates a conda environment with all required dependencies.
# Requires: conda, CUDA 12.1+ compatible GPU
#
# Usage:
#   bash scripts/install.sh

set -e

echo "=== Setting up HALOs environment ==="

# Create conda environment
conda create -y -n halos python=3.10.14
eval "$(conda shell.bash hook)"
conda activate halos

# Install PyTorch with CUDA 12.1
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Install Flash Attention (optional, requires compatible GPU)
pip install flash-attn==2.6.3 --no-build-isolation || echo "Flash Attention install failed; continuing without it"

# Install core dependencies
pip install \
    transformers==4.51.3 \
    peft==0.12.0 \
    datasets==2.20.0 \
    accelerate==0.33.0 \
    hydra-core==1.3.2 \
    omegaconf \
    wandb \
    numpy \
    pandas \
    tqdm

# Optional: Install evaluation tools
pip install alpaca-eval openai || echo "Optional eval tools install skipped"

echo ""
echo "=== Setup complete ==="
echo "Activate the environment with: conda activate halos"
echo "Run training with: python scripts/train.py --help"
