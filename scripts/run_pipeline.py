#!/usr/bin/env python3
"""
End-to-end pipeline runner: SFT then Alignment in sequence.

Convenience script that runs both stages of the offline alignment pipeline
without requiring two separate commands. Internally calls the train.py
entry point twice with appropriate configurations.

Usage:
    python scripts/run_pipeline.py \\
        --model_name meta-llama/Meta-Llama-3-8B \\
        --model_arch llama \\
        --train_datasets ultrabin \\
        --test_datasets ultrabin \\
        --alignment_method dpo \\
        --exp_prefix llama3 \\
        --output_dir outputs

    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

ALIGNMENT_METHODS = ["dpo", "kto", "grpo", "cdpo", "ipo", "simpo", "slic"]


def run_stage(stage_name: str, args: list) -> None:
    """Run a training stage as a subprocess.

    Args:
        stage_name: Display name for the stage.
        args: Command-line arguments for train.py.
    """
    logger.info(f"{'='*60}")
    logger.info(f"Starting: {stage_name}")
    logger.info(f"{'='*60}")

    cmd = [sys.executable, str(Path(__file__).parent / "train.py")] + args
    logger.info(f"Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        logger.error(f"{stage_name} failed with return code {result.returncode}")
        sys.exit(result.returncode)

    logger.info(f"{stage_name} completed successfully!")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="HuggingFace model ID (e.g., meta-llama/Meta-Llama-3-8B)",
    )
    parser.add_argument(
        "--model_arch",
        type=str,
        default="llama",
        choices=["llama", "mistral", "gemma", "qwen"],
        help="Model architecture (determines FSDP wrapping). Default: llama",
    )
    parser.add_argument(
        "--train_datasets",
        type=str,
        nargs="+",
        required=True,
        help="Training dataset name(s) (e.g., ultrabin hh shp)",
    )
    parser.add_argument(
        "--test_datasets",
        type=str,
        nargs="+",
        required=True,
        help="Evaluation dataset name(s)",
    )
    parser.add_argument(
        "--alignment_method",
        type=str,
        default="dpo",
        choices=ALIGNMENT_METHODS,
        help="Alignment loss method. Default: dpo",
    )
    parser.add_argument(
        "--exp_prefix",
        type=str,
        default="experiment",
        help="Prefix for experiment names. Default: experiment",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Base output directory. Default: outputs",
    )
    parser.add_argument(
        "--sft_lr",
        type=float,
        default=5e-6,
        help="Learning rate for SFT stage. Default: 5e-6",
    )
    parser.add_argument(
        "--alignment_lr",
        type=float,
        default=5e-7,
        help="Learning rate for alignment stage. Default: 5e-7",
    )
    parser.add_argument(
        "--sft_epochs",
        type=int,
        default=1,
        help="Number of SFT epochs. Default: 1",
    )
    parser.add_argument(
        "--alignment_epochs",
        type=int,
        default=1,
        help="Number of alignment epochs. Default: 1",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size per device. Default: 32",
    )
    parser.add_argument(
        "--use_peft",
        action="store_true",
        help="Use LoRA for parameter-efficient training",
    )
    parser.add_argument(
        "--skip_sft",
        action="store_true",
        help="Skip SFT stage (use --sft_checkpoint instead)",
    )
    parser.add_argument(
        "--sft_checkpoint",
        type=str,
        default=None,
        help="Path to existing SFT checkpoint (skip SFT stage)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Override alignment loss beta parameter",
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="halos",
        help="WandB project name. Default: halos",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Disable WandB logging",
    )

    args = parser.parse_args()

    datasets_str = f"[{','.join(args.train_datasets)}]"
    test_datasets_str = f"[{','.join(args.test_datasets)}]"

    sft_exp_name = f"{args.exp_prefix}_sft"
    sft_checkpoint = args.sft_checkpoint or os.path.join(
        args.output_dir, sft_exp_name, "FINAL"
    )

    # --- Stage 1: SFT ---
    if not args.skip_sft and args.sft_checkpoint is None:
        sft_args = [
            f"loss=sft",
            f"model={args.model_arch}",
            f"model.name_or_path={args.model_name}",
            f"train_datasets={datasets_str}",
            f"test_datasets={test_datasets_str}",
            f"exp_name={sft_exp_name}",
            f"lr={args.sft_lr}",
            f"n_epochs={args.sft_epochs}",
            f"model.batch_size={args.batch_size}",
            f"cache_dir={args.output_dir}",
            f"wandb.project={args.wandb_project}",
        ]
        if args.use_peft:
            sft_args.append("model.use_peft=true")
        if args.no_wandb:
            sft_args.append("wandb.enabled=false")

        run_stage("Stage 1: Supervised Fine-Tuning (SFT)", sft_args)
    else:
        logger.info(f"Skipping SFT stage; using checkpoint: {sft_checkpoint}")

    # --- Stage 2: Alignment ---
    alignment_exp_name = f"{args.exp_prefix}_{args.alignment_method}"
    alignment_args = [
        f"loss={args.alignment_method}",
        f"model={args.model_arch}",
        f"model.name_or_path={args.model_name}",
        f"model.load_from={sft_checkpoint}",
        f"train_datasets={datasets_str}",
        f"test_datasets={test_datasets_str}",
        f"exp_name={alignment_exp_name}",
        f"lr={args.alignment_lr}",
        f"n_epochs={args.alignment_epochs}",
        f"model.batch_size={args.batch_size}",
        f"cache_dir={args.output_dir}",
        f"wandb.project={args.wandb_project}",
    ]
    if args.beta is not None:
        alignment_args.append(f"loss.beta={args.beta}")
    if args.use_peft:
        alignment_args.append("model.use_peft=true")
    if args.no_wandb:
        alignment_args.append("wandb.enabled=false")

    run_stage(
        f"Stage 2: Alignment Training ({args.alignment_method.upper()})",
        alignment_args,
    )

    # Summary
    final_checkpoint = os.path.join(args.output_dir, alignment_exp_name, "FINAL")
    logger.info(f"{'='*60}")
    logger.info("Pipeline complete!")
    logger.info(f"SFT checkpoint:       {sft_checkpoint}")
    logger.info(f"Aligned checkpoint:   {final_checkpoint}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
