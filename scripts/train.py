#!/usr/bin/env python3
"""
Main training entry point for the HALOs Offline SFT + Alignment Pipeline.

Orchestrates model loading, data preparation, trainer initialization, and
the training loop. Uses Hydra for configuration management and HuggingFace
Accelerate for distributed training with FSDP.

Usage:
    # SFT training
    python scripts/train.py \\
        loss=sft model=llama \\
        model.name_or_path=meta-llama/Meta-Llama-3-8B \\
        train_datasets=[ultrabin] test_datasets=[ultrabin] \\
        exp_name=llama3_sft

    # DPO alignment (after SFT)
    python scripts/train.py \\
        loss=dpo model=llama \\
        model.name_or_path=meta-llama/Meta-Llama-3-8B \\
        model.load_from=outputs/llama3_sft/FINAL \\
        train_datasets=[ultrabin] test_datasets=[ultrabin] \\
        exp_name=llama3_dpo

    # KTO alignment with binary feedback
    python scripts/train.py \\
        loss=kto model=llama \\
        model.name_or_path=meta-llama/Meta-Llama-3-8B \\
        model.load_from=outputs/llama3_sft/FINAL \\
        train_datasets=[path/to/binary_feedback.json] \\
        test_datasets=[ultrabin] \\
        exp_name=llama3_kto
"""

import logging
import os
import sys
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.reference import ReferenceModelWrapper
from src.training.dataloader import (
    GroupUnpairedPreferenceDataLoader,
    PairedPreferenceDataLoader,
    SFTDataLoader,
    UnpairedPreferenceDataLoader,
)
from src.training.trainers import (
    BasicTrainer,
    CDPOTrainer,
    DPOTrainer,
    GRPOTrainer,
    IPOTrainer,
    KTOTrainer,
    SFTTrainer,
    SLiCTrainer,
    SimPOTrainer,
)
from src.utils.helpers import disable_dropout, on_rank0, rank0_print

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Trainer and DataLoader registries
TRAINERS = {
    "SFTTrainer": SFTTrainer,
    "DPOTrainer": DPOTrainer,
    "CDPOTrainer": CDPOTrainer,
    "IPOTrainer": IPOTrainer,
    "SimPOTrainer": SimPOTrainer,
    "SLiCTrainer": SLiCTrainer,
    "KTOTrainer": KTOTrainer,
    "GRPOTrainer": GRPOTrainer,
}

DATALOADERS = {
    "SFTDataLoader": SFTDataLoader,
    "PairedPreferenceDataLoader": PairedPreferenceDataLoader,
    "UnpairedPreferenceDataLoader": UnpairedPreferenceDataLoader,
    "GroupUnpairedPreferenceDataLoader": GroupUnpairedPreferenceDataLoader,
}


def main(config: DictConfig) -> None:
    """Run the training pipeline.

    Args:
        config: Hydra configuration with model, loss, dataset, and training params.
    """
    # Resolve config
    OmegaConf.resolve(config)
    rank0_print(f"Configuration:\n{OmegaConf.to_yaml(config)}")

    # Initialize Accelerator for distributed training
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(kwargs_handlers=[ddp_kwargs])

    # Set seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # Calculate batch sizes
    n_processes = accelerator.num_processes
    total_batch_size = config.model.batch_size
    gradient_accumulation_steps = config.model.get("gradient_accumulation_steps", 1)
    microbatch_size = total_batch_size // (n_processes * gradient_accumulation_steps)
    rank0_print(
        f"Batch size: {total_batch_size} = "
        f"{n_processes} processes x {gradient_accumulation_steps} grad accum x "
        f"{microbatch_size} microbatch"
    )

    # Initialize WandB
    if config.wandb.get("enabled", False) and on_rank0():
        import wandb

        wandb.init(
            project=config.wandb.project,
            entity=config.wandb.get("entity"),
            name=config.exp_name,
            config=OmegaConf.to_container(config, resolve=True),
            tags=config.wandb.get("tags", []),
        )

    # Load tokenizer
    tokenizer_path = config.model.get("load_from") or config.model.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    # Set pad token if missing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Apply chat template if not present
    if tokenizer.chat_template is None:
        template_path = Path(__file__).resolve().parent.parent / "config" / "template.jinja"
        if template_path.exists():
            tokenizer.chat_template = template_path.read_text()
            rank0_print("Applied ChatML template from config/template.jinja")

    # Resolve DataLoader and Trainer classes from loss config
    trainer_name = config.loss.trainer
    dataloader_name = config.loss.dataloader

    if trainer_name not in TRAINERS:
        raise ValueError(f"Unknown trainer: {trainer_name}. Available: {list(TRAINERS.keys())}")
    if dataloader_name not in DATALOADERS:
        raise ValueError(f"Unknown dataloader: {dataloader_name}. Available: {list(DATALOADERS.keys())}")

    TrainerClass = TRAINERS[trainer_name]
    DataLoaderClass = DATALOADERS[dataloader_name]

    # Create data loaders
    rank0_print(f"Creating {dataloader_name} for train/eval...")
    train_dataloader = DataLoaderClass(
        dataset_names=list(config.train_datasets),
        tokenizer=tokenizer,
        split="train",
        batch_size=microbatch_size,
        max_length=config.model.max_length,
        max_prompt_length=config.model.max_prompt_length,
        n_processes=n_processes,
        process_index=accelerator.process_index,
        seed=config.seed,
    )
    eval_dataloader = DataLoaderClass(
        dataset_names=list(config.test_datasets),
        tokenizer=tokenizer,
        split="test",
        batch_size=config.model.get("eval_batch_size", microbatch_size),
        max_length=config.model.max_length,
        max_prompt_length=config.model.max_prompt_length,
        n_processes=n_processes,
        process_index=accelerator.process_index,
        seed=config.seed,
    )

    # Load policy model
    rank0_print(f"Loading policy model: {config.model.name_or_path}")
    dtype = getattr(torch, config.model.get("policy_dtype", "bfloat16"))
    policy = AutoModelForCausalLM.from_pretrained(
        config.model.get("load_from") or config.model.name_or_path,
        torch_dtype=dtype,
        attn_implementation=config.model.get("attn_implementation", "eager"),
    )

    # Apply LoRA if configured
    if config.model.get("use_peft", False):
        from peft import LoraConfig, get_peft_model

        peft_config = LoraConfig(
            r=config.model.peft.lora_r,
            lora_alpha=config.model.peft.lora_alpha,
            lora_dropout=config.model.peft.lora_dropout,
            target_modules=config.model.peft.target_modules,
            task_type="CAUSAL_LM",
        )
        policy = get_peft_model(policy, peft_config)
        rank0_print(f"Applied LoRA: r={config.model.peft.lora_r}, alpha={config.model.peft.lora_alpha}")
        policy.print_trainable_parameters()

    # Enable gradient checkpointing
    if config.model.get("activation_checkpointing", False):
        policy.gradient_checkpointing_enable()

    # Load reference model (for preference methods)
    reference_model = None
    if TrainerClass.use_reference_model:
        rank0_print("Loading reference model...")
        ref_dtype = getattr(torch, config.model.get("reference_dtype", "bfloat16"))

        if config.get("cache_reference_logprobs", False):
            # Cache logprobs and free model
            ref_model = AutoModelForCausalLM.from_pretrained(
                config.model.get("load_from") or config.model.name_or_path,
                torch_dtype=ref_dtype,
            ).to(accelerator.device)
            reference_model = ReferenceModelWrapper(
                model=ref_model,
                tokenizer=tokenizer,
                train_iterator=train_dataloader,
                accelerator=accelerator,
                cache_dir=os.path.join(config.cache_dir, config.exp_name),
            )
        else:
            reference_model = AutoModelForCausalLM.from_pretrained(
                config.model.get("load_from") or config.model.name_or_path,
                torch_dtype=ref_dtype,
                attn_implementation=config.model.get("attn_implementation", "eager"),
            )
            reference_model.eval()
            for param in reference_model.parameters():
                param.requires_grad = False

    # Prepare with accelerator
    policy = accelerator.prepare(policy)
    if reference_model is not None and not isinstance(reference_model, ReferenceModelWrapper):
        reference_model = accelerator.prepare(reference_model)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=config.lr,
        weight_decay=config.get("weight_decay", 0.01),
        betas=(config.get("beta1", 0.9), config.get("beta2", 0.999)),
        eps=config.get("eps", 1e-8),
    )

    # Create scheduler
    total_steps = config.n_epochs * len(list(train_dataloader.dataset.keys())) // total_batch_size
    warmup_steps = int(config.get("warmup", 0.1) * total_steps)

    if config.loss.get("trainer") == "SFTTrainer":
        # Cosine annealing for SFT
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps - warmup_steps, 1)
        )
    else:
        # Constant LR for alignment
        scheduler = torch.optim.lr_scheduler.ConstantLR(
            optimizer, factor=1.0, total_iters=total_steps
        )

    optimizer, scheduler = accelerator.prepare(optimizer, scheduler)

    # Initialize trainer
    rank0_print(f"Initializing {trainer_name}...")
    trainer = TrainerClass(
        tokenizer=tokenizer,
        config=config,
        train_iterator=train_dataloader,
        eval_iterator=eval_dataloader,
        accelerator=accelerator,
        optimizer=optimizer,
        scheduler=scheduler,
        policy=policy,
        reference_model=reference_model,
    )

    # Train
    trainer.train()

    # Save final model
    trainer.save(final_save=True)

    rank0_print("Pipeline complete!")


@hydra.main(version_base=None, config_path="../config", config_name="config")
def hydra_main(config: DictConfig) -> None:
    """Hydra entry point."""
    main(config)


if __name__ == "__main__":
    hydra_main()
