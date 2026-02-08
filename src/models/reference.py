"""
Reference model wrapper with optional logprob caching.

Provides a memory-efficient way to use reference models during preference
training by precomputing and caching all reference log probabilities, then
releasing the model from GPU memory.
"""

import logging
import os
import pickle
from typing import Any, Dict, Iterator, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ReferenceModelWrapper:
    """Wraps a reference model to precompute and cache log probabilities.

    During initialization, iterates through the training data, computes
    reference log probs for every example, and saves them to disk. The
    reference model is then deleted from GPU memory. Subsequent forward()
    calls return cached values by looking up token IDs.

    This significantly reduces GPU memory usage during alignment training
    since the reference model doesn't need to stay loaded.

    Args:
        model: The reference model (will be deleted after caching).
        tokenizer: Tokenizer for the model.
        train_iterator: Iterator over training batches.
        accelerator: HuggingFace Accelerator.
        cache_dir: Directory to save cached logprobs.
        max_length: Maximum sequence length.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        train_iterator: Iterator,
        accelerator: Any,
        cache_dir: str = ".cache",
        max_length: int = 1250,
    ):
        self.cache_path = os.path.join(cache_dir, "reference_logprobs.pkl")
        self.cached_logprobs: Dict[str, torch.Tensor] = {}
        self.device = accelerator.device

        os.makedirs(cache_dir, exist_ok=True)

        if os.path.exists(self.cache_path):
            logger.info(f"Loading cached reference logprobs from {self.cache_path}")
            with open(self.cache_path, "rb") as f:
                self.cached_logprobs = pickle.load(f)
            logger.info(f"Loaded {len(self.cached_logprobs)} cached entries")
            return

        logger.info("Precomputing reference model log probabilities...")
        model.eval()

        with torch.no_grad():
            for batch in tqdm(train_iterator, desc="Caching ref logprobs"):
                batch = {
                    k: v.to(accelerator.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                logits = outputs.logits

                # Compute per-sequence log probs
                shift_logits = logits[:, :-1, :]
                shift_labels = batch["labels"][:, 1:]
                shift_mask = (shift_labels != -100).float()

                per_token_logps = torch.gather(
                    F.log_softmax(shift_logits, dim=-1),
                    dim=2,
                    index=shift_labels.clamp(min=0).unsqueeze(2),
                ).squeeze(2)

                seq_logps = (per_token_logps * shift_mask).sum(dim=-1)

                # Cache by input_ids hash
                for i in range(batch["input_ids"].shape[0]):
                    ids = batch["input_ids"][i]
                    # Remove padding for key
                    mask = batch["attention_mask"][i].bool()
                    key = tuple(ids[mask].cpu().tolist())
                    self.cached_logprobs[str(key)] = seq_logps[i].cpu()

        # Save cache
        with open(self.cache_path, "wb") as f:
            pickle.dump(self.cached_logprobs, f)
        logger.info(f"Cached {len(self.cached_logprobs)} reference logprobs to {self.cache_path}")

        # Free the model
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Reference model freed from memory")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Look up cached log probabilities for the given inputs.

        Args:
            input_ids: Input token IDs.
            attention_mask: Attention mask.
            labels: Target labels (unused, for API compatibility).

        Returns:
            Cached log probabilities, shape (batch_size,).
        """
        logps = []
        for i in range(input_ids.shape[0]):
            mask = attention_mask[i].bool()
            key = str(tuple(input_ids[i][mask].cpu().tolist()))
            if key in self.cached_logprobs:
                logps.append(self.cached_logprobs[key].to(self.device))
            else:
                logger.warning("Cache miss for reference logprobs; returning 0")
                logps.append(torch.tensor(0.0, device=self.device))

        return torch.stack(logps)
