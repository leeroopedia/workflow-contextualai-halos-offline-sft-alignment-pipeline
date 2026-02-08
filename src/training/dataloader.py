"""
Data loading and batching for training.

Provides DataLoader classes that tokenize, pad, and batch training examples
for different training paradigms: SFT, paired preference, and unpaired preference.
"""

import logging
import random
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence

from src.data.dataset import Dataset, Example
from src.data.loaders import get_dataset

logger = logging.getLogger(__name__)


class DataLoader:
    """Base DataLoader that handles dataset loading, tokenization, and batching.

    Args:
        dataset_names: List of dataset names or file paths to load.
        tokenizer: HuggingFace tokenizer with chat template support.
        split: 'train' or 'test'.
        batch_size: Microbatch size per process.
        max_length: Maximum total sequence length (prompt + response).
        max_prompt_length: Maximum prompt length (truncated from left).
        n_processes: Number of distributed processes (for sharding).
        process_index: Index of this process (for sharding).
        seed: Random seed for shuffling.
    """

    def __init__(
        self,
        dataset_names: List[str],
        tokenizer: Any,
        split: str = "train",
        batch_size: int = 1,
        max_length: int = 1250,
        max_prompt_length: int = 625,
        n_processes: int = 1,
        process_index: int = 0,
        seed: int = 0,
    ):
        self.tokenizer = tokenizer
        self.split = split
        self.batch_size = batch_size
        self.max_length = max_length
        self.max_prompt_length = max_prompt_length
        self.n_processes = n_processes
        self.process_index = process_index
        self.seed = seed

        # Load and merge datasets
        self.dataset = Dataset()
        for name in dataset_names:
            ds = get_dataset(name, split=split)
            for key, example in ds.items():
                self.dataset.add(f"{name}_{key}", example)

        logger.info(
            f"DataLoader initialized: {len(self.dataset)} examples, "
            f"split={split}, batch_size={batch_size}"
        )

    def tokenize_batch_element(
        self,
        prompt: List[Dict[str, str]],
        generation: List[Dict[str, str]],
        truncation_mode: str = "keep_end",
    ) -> Dict[str, torch.Tensor]:
        """Tokenize a single (prompt, generation) pair.

        The prompt tokens are masked with label=-100 so that loss is only
        computed on the generation tokens.

        Args:
            prompt: Conversation turns for the prompt.
            generation: Conversation turns for the generation.
            truncation_mode: 'keep_end' (default) or 'keep_start'.

        Returns:
            Dict with 'input_ids', 'attention_mask', 'labels' tensors.
        """
        full_conversation = prompt + generation
        full_text = self.tokenizer.apply_chat_template(
            full_conversation, tokenize=False, add_generation_prompt=False
        )
        prompt_text = self.tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True
        )

        full_tokens = self.tokenizer(
            full_text, add_special_tokens=False, return_tensors="pt"
        )
        prompt_tokens = self.tokenizer(
            prompt_text, add_special_tokens=False, return_tensors="pt"
        )

        input_ids = full_tokens["input_ids"][0]
        attention_mask = full_tokens["attention_mask"][0]
        prompt_len = prompt_tokens["input_ids"].shape[1]

        # Truncate to max_length
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]

        # Truncate prompt if needed
        if prompt_len > self.max_prompt_length:
            if truncation_mode == "keep_end":
                # Keep the end of the prompt
                excess = prompt_len - self.max_prompt_length
                prompt_len = self.max_prompt_length
            else:
                prompt_len = self.max_prompt_length

        # Create labels: -100 for prompt tokens, input_ids for generation tokens
        labels = input_ids.clone()
        labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def collate(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """Pad and collate a list of tokenized elements into a batch.

        Args:
            batch: List of dicts from tokenize_batch_element.

        Returns:
            Batched dict with padded tensors.
        """
        pad_token_id = self.tokenizer.pad_token_id or 0

        input_ids = pad_sequence(
            [b["input_ids"] for b in batch],
            batch_first=True,
            padding_value=pad_token_id,
        )
        attention_mask = pad_sequence(
            [b["attention_mask"] for b in batch],
            batch_first=True,
            padding_value=0,
        )
        labels = pad_sequence(
            [b["labels"] for b in batch],
            batch_first=True,
            padding_value=-100,
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def get_process_data(self, all_keys: List[str]) -> List[str]:
        """Shard data across processes for distributed training.

        Args:
            all_keys: All dataset keys.

        Returns:
            Keys assigned to this process.
        """
        keys_per_process = len(all_keys) // self.n_processes
        start = self.process_index * keys_per_process
        end = start + keys_per_process
        if self.process_index == self.n_processes - 1:
            end = len(all_keys)
        return all_keys[start:end]


class SFTDataLoader(DataLoader):
    """DataLoader for supervised fine-tuning.

    Yields microbatches of (prompt, best_response) pairs. Each example's
    sft_index determines which generation to use as the target.
    """

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        keys = list(self.dataset.keys())
        random.Random(self.seed).shuffle(keys)
        keys = self.get_process_data(keys)

        batch = []
        for key in keys:
            example = self.dataset[key]
            if not example.generations:
                continue

            gen_idx = min(example.sft_index, len(example.generations) - 1)
            element = self.tokenize_batch_element(
                example.prompt, example.generations[gen_idx]
            )
            batch.append(element)

            if len(batch) == self.batch_size:
                yield self.collate(batch)
                batch = []

        if batch:
            yield self.collate(batch)


class PairedPreferenceDataLoader(DataLoader):
    """DataLoader for paired preference methods (DPO, CDPO, IPO, SimPO, SLiC).

    Each microbatch contains chosen and rejected responses for the same prompt.
    Yields dicts with 'chosen_*' and 'rejected_*' keys.
    """

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        # Flatten all preference pairs
        all_pairs = []
        for key in self.dataset.keys():
            example = self.dataset[key]
            for preferred_idx, dispreferred_idx in example.pairs:
                all_pairs.append((key, preferred_idx, dispreferred_idx))

        random.Random(self.seed).shuffle(all_pairs)

        # Shard across processes
        pairs_per_process = len(all_pairs) // max(self.n_processes, 1)
        start = self.process_index * pairs_per_process
        end = start + pairs_per_process
        if self.process_index == self.n_processes - 1:
            end = len(all_pairs)
        process_pairs = all_pairs[start:end]

        batch_chosen = []
        batch_rejected = []

        for key, pref_idx, dispref_idx in process_pairs:
            example = self.dataset[key]

            chosen = self.tokenize_batch_element(
                example.prompt, example.generations[pref_idx]
            )
            rejected = self.tokenize_batch_element(
                example.prompt, example.generations[dispref_idx]
            )
            batch_chosen.append(chosen)
            batch_rejected.append(rejected)

            if len(batch_chosen) == self.batch_size:
                chosen_batch = self.collate(batch_chosen)
                rejected_batch = self.collate(batch_rejected)
                yield {
                    **{f"chosen_{k}": v for k, v in chosen_batch.items()},
                    **{f"rejected_{k}": v for k, v in rejected_batch.items()},
                }
                batch_chosen = []
                batch_rejected = []

        if batch_chosen:
            chosen_batch = self.collate(batch_chosen)
            rejected_batch = self.collate(batch_rejected)
            yield {
                **{f"chosen_{k}": v for k, v in chosen_batch.items()},
                **{f"rejected_{k}": v for k, v in rejected_batch.items()},
            }


class UnpairedPreferenceDataLoader(DataLoader):
    """DataLoader for unpaired preference methods (KTO, PPO).

    Handles both naturally unpaired (binary) feedback and paired data
    converted to unpaired format. Each batch element has a 'status' field
    indicating whether the response is desirable or undesirable.
    """

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        # Flatten all examples with desirability labels
        all_items = []
        for key in self.dataset.keys():
            example = self.dataset[key]
            for gen_idx, gen in enumerate(example.generations):
                if example.desirable:
                    is_desirable = example.desirable[gen_idx] if gen_idx < len(example.desirable) else True
                elif example.pairs:
                    preferred_indices = {p[0] for p in example.pairs}
                    is_desirable = gen_idx in preferred_indices
                else:
                    is_desirable = gen_idx == example.sft_index

                all_items.append((key, gen_idx, is_desirable))

        random.Random(self.seed).shuffle(all_items)

        # Shard
        items_per_process = len(all_items) // max(self.n_processes, 1)
        start = self.process_index * items_per_process
        end = start + items_per_process
        if self.process_index == self.n_processes - 1:
            end = len(all_items)
        process_items = all_items[start:end]

        batch = []
        statuses = []

        for key, gen_idx, is_desirable in process_items:
            example = self.dataset[key]
            element = self.tokenize_batch_element(
                example.prompt, example.generations[gen_idx]
            )
            batch.append(element)
            statuses.append(1.0 if is_desirable else 0.0)

            if len(batch) == self.batch_size:
                collated = self.collate(batch)
                collated["status"] = torch.tensor(statuses, dtype=torch.float32)
                yield collated
                batch = []
                statuses = []

        if batch:
            collated = self.collate(batch)
            collated["status"] = torch.tensor(statuses, dtype=torch.float32)
            yield collated


class GroupUnpairedPreferenceDataLoader(DataLoader):
    """DataLoader for GRPO that groups outputs from the same prompt.

    Each batch contains multiple outputs per prompt, enabling group-level
    advantage normalization within the batch.
    """

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        keys = list(self.dataset.keys())
        random.Random(self.seed).shuffle(keys)
        keys = self.get_process_data(keys)

        batch = []
        statuses = []
        group_ids = []

        for group_id, key in enumerate(keys):
            example = self.dataset[key]
            for gen_idx, gen in enumerate(example.generations):
                if example.desirable:
                    is_desirable = example.desirable[gen_idx] if gen_idx < len(example.desirable) else True
                elif example.pairs:
                    preferred_indices = {p[0] for p in example.pairs}
                    is_desirable = gen_idx in preferred_indices
                else:
                    is_desirable = gen_idx == example.sft_index

                element = self.tokenize_batch_element(
                    example.prompt, example.generations[gen_idx]
                )
                batch.append(element)
                statuses.append(1.0 if is_desirable else 0.0)
                group_ids.append(group_id)

                if len(batch) == self.batch_size:
                    collated = self.collate(batch)
                    collated["status"] = torch.tensor(statuses, dtype=torch.float32)
                    collated["group_id"] = torch.tensor(group_ids, dtype=torch.long)
                    yield collated
                    batch = []
                    statuses = []
                    group_ids = []

        if batch:
            collated = self.collate(batch)
            collated["status"] = torch.tensor(statuses, dtype=torch.float32)
            collated["group_id"] = torch.tensor(group_ids, dtype=torch.long)
            yield collated
