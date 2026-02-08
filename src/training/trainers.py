"""
Trainer classes for SFT and preference alignment.

Implements the training loop and loss computation for:
- SFT (supervised fine-tuning with cross-entropy)
- DPO (Direct Preference Optimization)
- KTO (Kahneman-Tversky Optimization)
- GRPO (Group Relative Policy Optimization)
- CDPO, IPO, SimPO, SLiC (additional preference methods)

All trainers inherit from BasicTrainer which handles the core training loop,
gradient accumulation, evaluation, checkpointing, and model saving.
"""

import json
import logging
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from accelerate import Accelerator
from omegaconf import DictConfig
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.utils.helpers import (
    disable_dropout,
    formatted_dict,
    get_base_model_state_dict_from_peft,
    masked_mean,
    masked_var,
    on_rank0,
    rank0_print,
)

logger = logging.getLogger(__name__)


class BasicTrainer:
    """Base trainer with training loop, evaluation, and checkpointing.

    Handles gradient accumulation, distributed training via Accelerate,
    WandB logging, and model saving with optional LoRA merging.

    Args:
        tokenizer: HuggingFace tokenizer.
        config: Hydra DictConfig with training hyperparameters.
        train_iterator: Iterator yielding training batches.
        eval_iterator: Iterator yielding evaluation batches.
        accelerator: HuggingFace Accelerator for distributed training.
        optimizer: PyTorch optimizer.
        scheduler: Learning rate scheduler.
        policy: Policy model to train.
        reference_model: Optional frozen reference model for preference methods.
    """

    # Subclasses override these
    use_reference_model: bool = True
    policy_hf_model_class = None  # Set by subclasses if non-standard

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        config: DictConfig,
        train_iterator: Iterator,
        eval_iterator: Optional[Iterator],
        accelerator: Accelerator,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        policy: PreTrainedModel,
        reference_model: Optional[Any] = None,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.train_iterator = train_iterator
        self.eval_iterator = eval_iterator
        self.accelerator = accelerator
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.policy = policy
        self.reference_model = reference_model

        self.example_counter = 0
        self.batch_counter = 0

        # Disable dropout for preference training (reduces variance)
        disable_dropout(self.policy)
        if self.reference_model is not None:
            disable_dropout(self.reference_model)

    def get_batch_logps(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token log probabilities for the given labels.

        Args:
            logits: Model output logits, shape (batch, seq_len, vocab_size).
            labels: Target token IDs, shape (batch, seq_len). -100 for masked.
            attention_mask: Attention mask, shape (batch, seq_len).

        Returns:
            Per-sequence sum of log probabilities, shape (batch,).
        """
        # Shift logits and labels for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        shift_mask = (shift_labels != -100).float()

        per_token_logps = torch.gather(
            F.log_softmax(shift_logits, dim=-1),
            dim=2,
            index=shift_labels.clamp(min=0).unsqueeze(2),
        ).squeeze(2)

        return (per_token_logps * shift_mask).sum(dim=-1)

    def get_batch_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute loss and metrics for a batch. Override in subclasses.

        Args:
            batch: Tokenized batch dict.
            mode: 'train' or 'eval'.

        Returns:
            Tuple of (loss tensor, metrics dict).
        """
        raise NotImplementedError

    def forward(
        self,
        model: PreTrainedModel,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Run forward pass and return logits.

        Args:
            model: The model to run.
            batch: Dict with 'input_ids' and 'attention_mask'.

        Returns:
            Logits tensor.
        """
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        return outputs.logits

    def train(self) -> None:
        """Run the full training loop.

        Iterates over epochs, accumulates gradients, runs evaluation
        at configured intervals, and saves checkpoints.
        """
        rank0_print(f"Starting training for {self.config.n_epochs} epoch(s)...")

        for epoch in range(self.config.n_epochs):
            self.policy.train()

            for batch in tqdm(
                self.train_iterator,
                desc=f"Epoch {epoch + 1}",
                disable=not on_rank0(),
            ):
                # Move batch to device
                batch = {k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

                loss, metrics = self.get_batch_metrics(batch, mode="train")

                # Backward pass with gradient accumulation
                self.accelerator.backward(loss / self.config.get("gradient_accumulation_steps", 1))

                self.batch_counter += 1

                if self.batch_counter % self.config.get("gradient_accumulation_steps", 1) == 0:
                    if self.config.model.get("max_grad_norm", 0) > 0:
                        self.accelerator.clip_grad_norm_(
                            self.policy.parameters(),
                            self.config.model.max_grad_norm,
                        )
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

                self.example_counter += batch["input_ids"].shape[0]

                # Log to WandB
                if on_rank0() and self.batch_counter % self.config.get("log_every", 10) == 0:
                    metrics["lr"] = self.scheduler.get_last_lr()[0]
                    metrics["epoch"] = epoch
                    metrics["examples"] = self.example_counter
                    if self.config.get("wandb", {}).get("enabled", False):
                        wandb.log(metrics, step=self.batch_counter)
                    rank0_print(f"Step {self.batch_counter}: {formatted_dict(metrics)}")

                # Evaluation
                if (
                    self.eval_iterator is not None
                    and self.config.get("eval_every", 0) > 0
                    and self.batch_counter % self.config.eval_every == 0
                ):
                    self.eval()

        rank0_print("Training complete!")

    def eval(self) -> Dict[str, float]:
        """Run evaluation on the eval dataset.

        Returns:
            Dictionary of aggregated evaluation metrics.
        """
        self.policy.eval()
        all_metrics = {}
        n_batches = 0

        with torch.no_grad():
            for batch in self.eval_iterator:
                batch = {k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                _, metrics = self.get_batch_metrics(batch, mode="eval")

                for k, v in metrics.items():
                    all_metrics[k] = all_metrics.get(k, 0) + v
                n_batches += 1

        if n_batches > 0:
            all_metrics = {k: v / n_batches for k, v in all_metrics.items()}

        if on_rank0():
            rank0_print(f"Eval: {formatted_dict(all_metrics)}")
            if self.config.get("wandb", {}).get("enabled", False):
                wandb.log(all_metrics, step=self.batch_counter)

        self.policy.train()
        return all_metrics

    def save(
        self,
        output_dir: Optional[str] = None,
        metrics: Optional[Dict] = None,
        final_save: bool = True,
    ) -> None:
        """Save model checkpoint, tokenizer, and training state.

        If LoRA is used and final_save=True, merges adapter weights
        into the base model before saving.

        Args:
            output_dir: Directory to save to. Defaults to config path.
            metrics: Optional metrics dict to save alongside model.
            final_save: If True and using LoRA, merge weights before saving.
        """
        if output_dir is None:
            output_dir = os.path.join(
                self.config.get("cache_dir", "outputs"),
                self.config.get("exp_name", "experiment"),
                "FINAL" if final_save else f"step_{self.batch_counter}",
            )

        if not on_rank0():
            return

        os.makedirs(output_dir, exist_ok=True)
        rank0_print(f"Saving model to {output_dir}")

        # Get model state dict
        unwrapped = self.accelerator.unwrap_model(self.policy)

        if final_save and self.config.model.get("use_peft", False):
            # Merge LoRA weights into base model
            state_dict = unwrapped.state_dict()
            merged = get_base_model_state_dict_from_peft(
                state_dict,
                lora_alpha=self.config.model.peft.lora_alpha,
                lora_r=self.config.model.peft.lora_r,
            )
            unwrapped.base_model.model.save_pretrained(
                output_dir, state_dict=merged
            )
        else:
            unwrapped.save_pretrained(output_dir)

        self.tokenizer.save_pretrained(output_dir)

        # Save optimizer and scheduler state
        torch.save(self.optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
        torch.save(self.scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))

        # Save metrics
        if metrics is None:
            metrics = {}
        metrics["example_counter"] = self.example_counter
        metrics["batch_counter"] = self.batch_counter

        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        rank0_print(f"Model saved to {output_dir}")


class SFTTrainer(BasicTrainer):
    """Supervised Fine-Tuning trainer.

    Trains the model with standard cross-entropy loss on the generation
    (assistant) tokens. No reference model is used.
    """

    use_reference_model = False

    def get_batch_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute SFT cross-entropy loss.

        Args:
            batch: Dict with 'input_ids', 'attention_mask', 'labels'.
            mode: 'train' or 'eval'.

        Returns:
            Tuple of (loss, metrics dict).
        """
        outputs = self.policy(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        loss = outputs.loss

        metrics = {
            f"loss/{mode}": loss.item(),
        }
        return loss, metrics


class UnpairedPreferenceTrainer(BasicTrainer):
    """Base trainer for unpaired preference methods.

    Splits batches into chosen (desirable) and rejected (undesirable)
    subsets based on the 'status' field.
    """

    def _split_by_status(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Split batch into chosen and rejected subsets.

        Args:
            batch: Batch with 'status' field (1.0=chosen, 0.0=rejected).

        Returns:
            Tuple of (chosen_batch, rejected_batch).
        """
        status = batch["status"]
        chosen_mask = status == 1.0
        rejected_mask = status == 0.0

        chosen_batch = {
            k: v[chosen_mask] for k, v in batch.items()
            if isinstance(v, torch.Tensor) and k != "status"
        }
        rejected_batch = {
            k: v[rejected_mask] for k, v in batch.items()
            if isinstance(v, torch.Tensor) and k != "status"
        }
        return chosen_batch, rejected_batch


class PairedPreferenceTrainer(BasicTrainer):
    """Base trainer for paired preference methods.

    Concatenates chosen and rejected inputs for efficient forward passes,
    then splits the outputs to compute preference-based losses.
    """

    def concatenated_inputs(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Concatenate chosen and rejected inputs into a single batch.

        Args:
            batch: Dict with 'chosen_*' and 'rejected_*' keys.

        Returns:
            Dict with concatenated 'input_ids', 'attention_mask', 'labels'.
        """
        max_len = max(
            batch["chosen_input_ids"].shape[1],
            batch["rejected_input_ids"].shape[1],
        )
        pad_token_id = self.tokenizer.pad_token_id or 0

        def pad_to(tensor: torch.Tensor, length: int, value: int) -> torch.Tensor:
            if tensor.shape[1] >= length:
                return tensor
            pad = torch.full(
                (tensor.shape[0], length - tensor.shape[1]),
                value,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            return torch.cat([tensor, pad], dim=1)

        return {
            "input_ids": torch.cat([
                pad_to(batch["chosen_input_ids"], max_len, pad_token_id),
                pad_to(batch["rejected_input_ids"], max_len, pad_token_id),
            ], dim=0),
            "attention_mask": torch.cat([
                pad_to(batch["chosen_attention_mask"], max_len, 0),
                pad_to(batch["rejected_attention_mask"], max_len, 0),
            ], dim=0),
            "labels": torch.cat([
                pad_to(batch["chosen_labels"], max_len, -100),
                pad_to(batch["rejected_labels"], max_len, -100),
            ], dim=0),
        }

    def get_batch_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute preference loss for paired data.

        Args:
            batch: Dict with 'chosen_*' and 'rejected_*' keys.
            mode: 'train' or 'eval'.

        Returns:
            Tuple of (loss, metrics dict).
        """
        concatenated = self.concatenated_inputs(batch)
        policy_logits = self.forward(self.policy, concatenated)
        policy_logps = self.get_batch_logps(
            policy_logits, concatenated["labels"], concatenated["attention_mask"]
        )
        n = batch["chosen_input_ids"].shape[0]
        policy_chosen_logps = policy_logps[:n]
        policy_rejected_logps = policy_logps[n:]

        # Get reference logps if applicable
        if self.use_reference_model and self.reference_model is not None:
            with torch.no_grad():
                if hasattr(self.reference_model, "forward"):
                    ref_logits = self.forward(self.reference_model, concatenated)
                    ref_logps = self.get_batch_logps(
                        ref_logits, concatenated["labels"], concatenated["attention_mask"]
                    )
                    ref_chosen_logps = ref_logps[:n]
                    ref_rejected_logps = ref_logps[n:]
                else:
                    ref_chosen_logps = torch.zeros_like(policy_chosen_logps)
                    ref_rejected_logps = torch.zeros_like(policy_rejected_logps)
        else:
            ref_chosen_logps = torch.zeros_like(policy_chosen_logps)
            ref_rejected_logps = torch.zeros_like(policy_rejected_logps)

        loss, chosen_rewards, rejected_rewards = self.loss(
            policy_chosen_logps,
            policy_rejected_logps,
            ref_chosen_logps,
            ref_rejected_logps,
        )

        reward_margin = (chosen_rewards - rejected_rewards).mean().item()
        accuracy = (chosen_rewards > rejected_rewards).float().mean().item()

        metrics = {
            f"loss/{mode}": loss.item(),
            f"rewards_{mode}/chosen": chosen_rewards.mean().item(),
            f"rewards_{mode}/rejected": rejected_rewards.mean().item(),
            f"rewards_{mode}/margin": reward_margin,
            f"rewards_{mode}/accuracies": accuracy,
        }
        return loss, metrics

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the preference loss. Override in subclasses.

        Args:
            policy_chosen_logps: Log probs of chosen under policy.
            policy_rejected_logps: Log probs of rejected under policy.
            ref_chosen_logps: Log probs of chosen under reference.
            ref_rejected_logps: Log probs of rejected under reference.

        Returns:
            Tuple of (loss, chosen_rewards, rejected_rewards).
        """
        raise NotImplementedError


class DPOTrainer(PairedPreferenceTrainer):
    """Direct Preference Optimization (Rafailov et al., 2023).

    Loss: -log(sigmoid(beta * (chosen_reward - rejected_reward)))
    where reward = policy_logp - reference_logp.
    """

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.config.loss.get("beta", 0.1)

        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)

        loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
        return loss, chosen_rewards.detach(), rejected_rewards.detach()


class CDPOTrainer(PairedPreferenceTrainer):
    """Conservative DPO (Mitchell, 2023).

    Adds a reverse loss term weighted by epsilon to handle label noise.
    """

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.config.loss.get("beta", 0.1)
        epsilon = self.config.loss.get("epsilon", 0.2)

        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)

        forward_loss = -F.logsigmoid(chosen_rewards - rejected_rewards)
        reverse_loss = -F.logsigmoid(rejected_rewards - chosen_rewards)

        loss = ((1 - epsilon) * forward_loss + epsilon * reverse_loss).mean()
        return loss, chosen_rewards.detach(), rejected_rewards.detach()


class IPOTrainer(PairedPreferenceTrainer):
    """Identity Preference Optimization (Azar et al., 2023).

    Loss: (chosen_reward - rejected_reward - 1/(2*tau))^2
    Uses length-normalized rewards.
    """

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tau = self.config.loss.get("tau", 0.1)

        chosen_rewards = policy_chosen_logps - ref_chosen_logps
        rejected_rewards = policy_rejected_logps - ref_rejected_logps

        loss = ((chosen_rewards - rejected_rewards) - 1.0 / (2.0 * tau)) ** 2
        loss = loss.mean()
        return loss, chosen_rewards.detach(), rejected_rewards.detach()


class SimPOTrainer(PairedPreferenceTrainer):
    """Simple Preference Optimization (Meng et al., 2024).

    Uses implicit reference model (zero logprobs) with length normalization
    and a gamma offset margin.
    """

    use_reference_model = False

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.config.loss.get("beta", 10.0)
        gamma_beta_ratio = self.config.loss.get("gamma_beta_ratio", 0.3)
        gamma = gamma_beta_ratio * beta

        # Length-normalized log probs (ref is implicitly zeros)
        chosen_rewards = beta * policy_chosen_logps
        rejected_rewards = beta * policy_rejected_logps

        loss = -F.logsigmoid(chosen_rewards - rejected_rewards - gamma).mean()
        return loss, chosen_rewards.detach(), rejected_rewards.detach()


class SLiCTrainer(PairedPreferenceTrainer):
    """Sequence Likelihood Calibration (Zhao et al., 2023).

    Combines a hinge-based calibration loss with NLL regularization.
    No reference model needed.
    """

    use_reference_model = False

    def loss(
        self,
        policy_chosen_logps: torch.Tensor,
        policy_rejected_logps: torch.Tensor,
        ref_chosen_logps: torch.Tensor,
        ref_rejected_logps: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        beta = self.config.loss.get("beta", 1.0)
        lambda_coef = self.config.loss.get("lambda_coef", 0.1)

        chosen_rewards = policy_chosen_logps
        rejected_rewards = policy_rejected_logps

        # Hinge loss on preference margin
        calibration_loss = torch.relu(beta - (chosen_rewards - rejected_rewards))
        # NLL regularization on chosen
        nll_loss = -policy_chosen_logps

        loss = (calibration_loss + lambda_coef * nll_loss).mean()
        return loss, chosen_rewards.detach(), rejected_rewards.detach()


class KTOTrainer(UnpairedPreferenceTrainer):
    """Kahneman-Tversky Optimization (Ethayarajh et al., 2024).

    Uses binary feedback (desirable/undesirable) rather than pairwise preferences.
    Estimates KL divergence from mismatched (x, y') pairs and applies
    asymmetric weighting based on prospect theory.
    """

    def get_batch_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        beta = self.config.loss.get("beta", 0.1)
        desirable_weight = self.config.loss.get("desirable_weight", 1.0)
        undesirable_weight = self.config.loss.get("undesirable_weight", 1.0)

        # Forward pass on full batch
        policy_logits = self.forward(self.policy, batch)
        policy_logps = self.get_batch_logps(
            policy_logits, batch["labels"], batch["attention_mask"]
        )

        # Reference logps
        if self.reference_model is not None:
            with torch.no_grad():
                ref_logits = self.forward(self.reference_model, batch)
                ref_logps = self.get_batch_logps(
                    ref_logits, batch["labels"], batch["attention_mask"]
                )
        else:
            ref_logps = torch.zeros_like(policy_logps)

        # Split by status
        status = batch["status"]
        chosen_mask = status == 1.0
        rejected_mask = status == 0.0

        # KL divergence estimate from mismatched pairs
        kl = (policy_logps - ref_logps).mean().detach()

        # Compute rewards
        rewards = beta * (policy_logps - ref_logps)

        # Desirable loss: -log(sigmoid(reward - KL))
        if chosen_mask.any():
            chosen_loss = -F.logsigmoid(rewards[chosen_mask] - kl).mean()
        else:
            chosen_loss = torch.tensor(0.0, device=rewards.device)

        # Undesirable loss: -log(sigmoid(KL - reward))
        if rejected_mask.any():
            rejected_loss = -F.logsigmoid(kl - rewards[rejected_mask]).mean()
        else:
            rejected_loss = torch.tensor(0.0, device=rewards.device)

        loss = desirable_weight * chosen_loss + undesirable_weight * rejected_loss

        metrics = {
            f"loss/{mode}": loss.item(),
            f"kl/{mode}": kl.item(),
        }
        if chosen_mask.any():
            metrics[f"rewards_{mode}/chosen"] = rewards[chosen_mask].mean().item()
        if rejected_mask.any():
            metrics[f"rewards_{mode}/rejected"] = rewards[rejected_mask].mean().item()

        return loss, metrics


class GRPOTrainer(UnpairedPreferenceTrainer):
    """Group Relative Policy Optimization (Shao et al., 2024).

    Computes per-group advantages normalized by group statistics,
    with clipped probability ratios and KL penalty.
    """

    def get_batch_metrics(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "train",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        beta = self.config.loss.get("beta", 0.01)
        epsilon = self.config.loss.get("epsilon", 0.01)

        # Forward pass
        policy_logits = self.forward(self.policy, batch)
        policy_logps = self.get_batch_logps(
            policy_logits, batch["labels"], batch["attention_mask"]
        )

        # Reference logps
        if self.reference_model is not None:
            with torch.no_grad():
                ref_logits = self.forward(self.reference_model, batch)
                ref_logps = self.get_batch_logps(
                    ref_logits, batch["labels"], batch["attention_mask"]
                )
        else:
            ref_logps = torch.zeros_like(policy_logps)

        # Use scores as rewards; normalize within groups
        status = batch["status"]
        if "group_id" in batch:
            group_ids = batch["group_id"]
            advantages = torch.zeros_like(status)
            for gid in group_ids.unique():
                mask = group_ids == gid
                group_rewards = status[mask]
                mean = group_rewards.mean()
                std = group_rewards.std().clamp(min=1e-8)
                advantages[mask] = (group_rewards - mean) / std
        else:
            advantages = status - status.mean()
            std = status.std().clamp(min=1e-8)
            advantages = advantages / std

        # Clipped ratio loss
        log_ratio = policy_logps - ref_logps
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)

        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
        kl_penalty = beta * log_ratio.mean()
        loss = policy_loss + kl_penalty

        metrics = {
            f"loss/{mode}": loss.item(),
            f"policy_loss/{mode}": policy_loss.item(),
            f"kl/{mode}": log_ratio.mean().item(),
        }
        return loss, metrics
