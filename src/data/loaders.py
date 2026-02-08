"""
Dataset loading functions.

Provides get_{name} functions that fetch datasets from HuggingFace Hub
or local JSON files and convert them into the internal Example/Dataset format.
Each loader handles the specific schema of its source dataset.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Optional

import numpy as np
from datasets import load_dataset

from src.data.dataset import Dataset, Example

logger = logging.getLogger(__name__)


def get_dataset(name: str, split: str = "train", **kwargs) -> Dataset:
    """Load a dataset by name.

    Dispatches to the appropriate get_{name} function, or loads from
    a local JSON file if the name is a file path.

    Args:
        name: Dataset name (e.g., 'ultrabin', 'hh', 'shp') or path to JSON file.
        split: One of 'train' or 'test'.
        **kwargs: Additional arguments passed to the specific loader.

    Returns:
        Dataset instance containing the loaded examples.

    Raises:
        ValueError: If the dataset name is not recognized.
    """
    # Check if name is a file path
    if Path(name).exists():
        if "feedback" in name.lower():
            return get_feedback(name, split)
        return get_sampled_data(name, split)

    loaders = {
        "alpacaeval": get_alpacaeval,
        "shp": get_shp,
        "hh": get_hh,
        "hh_helpful": get_hh_helpful,
        "hh_harmless": get_hh_harmless,
        "oasst": get_oasst,
        "ultrabin": get_ultrabin,
        "ultrachat": get_ultrachat,
        "ultrafeedback_armorm": get_ultrafeedback_armorm,
        "safe_rlhf": get_safe_rlhf,
    }

    if name not in loaders:
        raise ValueError(
            f"Unknown dataset '{name}'. Available: {list(loaders.keys())}. "
            f"Or provide a path to a JSON file."
        )

    logger.info(f"Loading dataset '{name}' (split={split})")
    return loaders[name](split, **kwargs)


def get_alpacaeval(split: str) -> Dataset:
    """Load AlpacaEval dataset (test split only, 805 instructions).

    Args:
        split: Must be 'test' for AlpacaEval.

    Returns:
        Dataset with instruction prompts (no generations).
    """
    if split != "test":
        logger.warning("AlpacaEval only has a test split; ignoring split='%s'", split)

    raw = load_dataset("tatsu-lab/alpaca_eval", "alpaca_eval", split="eval")
    dataset = Dataset()

    for row in raw:
        prompt = [{"role": "user", "content": row["instruction"]}]
        key = row["instruction"]
        example = Example(
            prompt=prompt,
            dataset_name="alpacaeval",
            original_prompt=row["instruction"],
        )
        dataset.add(key, example)

    logger.info(f"Loaded AlpacaEval: {len(dataset)} examples")
    return dataset


def get_sampled_data(samples_path: str, split: str) -> Dataset:
    """Load sampled model outputs from a JSON file.

    Args:
        samples_path: Path to JSON file with sampled outputs.
        split: 'train' or 'test'.

    Returns:
        Dataset with prompts and generated outputs.
    """
    with open(samples_path) as f:
        samples = json.load(f)

    dataset = Dataset()
    grouped = defaultdict(list)

    for sample in samples:
        if sample.get("split", "train") != split:
            continue
        key = str(sample.get("prompt_id", str(sample["prompt"])))
        grouped[key].append(sample)

    for key, group in grouped.items():
        prompt = group[0]["prompt"]
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]

        generations = []
        for s in group:
            output = s["output"]
            if isinstance(output, str):
                output = [{"role": "assistant", "content": output}]
            generations.append(output)

        example = Example(
            prompt=prompt,
            generations=generations,
            dataset_name="sampled",
        )
        dataset.add(key, example)

    logger.info(f"Loaded sampled data: {len(dataset)} examples from {samples_path}")
    return dataset


def get_feedback(feedback_path: str, split: str) -> Dataset:
    """Load feedback data (binary or pairwise) from a JSON file.

    Args:
        feedback_path: Path to JSON file with feedback entries.
        split: 'train' or 'test'.

    Returns:
        Dataset with feedback signals (pairs or desirable labels).
    """
    with open(feedback_path) as f:
        entries = json.load(f)

    dataset = Dataset()
    grouped = defaultdict(list)

    for entry in entries:
        if entry.get("split", "train") != split:
            continue
        key = str(entry.get("prompt_id", str(entry["prompt"])))
        grouped[key].append(entry)

    for key, group in grouped.items():
        feedback_type = group[0].get("type", "binary_feedback")
        prompt = group[0]["prompt"]
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]

        if feedback_type == "pairwise_feedback":
            generations = []
            pairs = []
            scores = []

            for entry in group:
                idx_a = len(generations)
                out_a = entry["output_A"]
                if isinstance(out_a, str):
                    out_a = [{"role": "assistant", "content": out_a}]
                generations.append(out_a)

                idx_b = len(generations)
                out_b = entry["output_B"]
                if isinstance(out_b, str):
                    out_b = [{"role": "assistant", "content": out_b}]
                generations.append(out_b)

                if entry["label"] == 0:
                    pairs.append((idx_a, idx_b))
                else:
                    pairs.append((idx_b, idx_a))

                scores.extend([entry.get("reward_A", 0.0), entry.get("reward_B", 0.0)])

            example = Example(
                prompt=prompt,
                generations=generations,
                pairs=pairs,
                scores=scores,
                dataset_name="feedback",
            )
        else:
            generations = []
            desirable = []
            scores = []

            for entry in group:
                output = entry["output"]
                if isinstance(output, str):
                    output = [{"role": "assistant", "content": output}]
                generations.append(output)
                desirable.append(bool(entry.get("label", 0)))
                scores.append(entry.get("reward", 0.0))

            example = Example(
                prompt=prompt,
                generations=generations,
                desirable=desirable,
                scores=scores,
                dataset_name="feedback",
            )

        dataset.add(key, example)

    logger.info(f"Loaded feedback data: {len(dataset)} examples from {feedback_path}")
    return dataset


def get_shp(split: str, max_pairs_per_prompt: int = 5, min_score_ratio: float = 2.0) -> Dataset:
    """Load Stanford Human Preferences dataset.

    Filters pairs by score ratio and limits pairs per prompt.

    Args:
        split: 'train' or 'test'.
        max_pairs_per_prompt: Maximum number of preference pairs per prompt.
        min_score_ratio: Minimum score ratio between preferred/dispreferred.

    Returns:
        Dataset with pairwise preferences.
    """
    raw = load_dataset("stanfordnlp/SHP", split=split)
    dataset = Dataset()
    grouped = defaultdict(list)

    for row in raw:
        grouped[row["post_id"]].append(row)

    for post_id, rows in grouped.items():
        prompt_text = rows[0]["history"]
        prompt = [{"role": "user", "content": prompt_text}]
        generations = []
        pairs = []

        valid_rows = [r for r in rows if r["score_ratio"] >= min_score_ratio]
        valid_rows = valid_rows[:max_pairs_per_prompt]

        for row in valid_rows:
            idx_a = len(generations)
            generations.append([{"role": "assistant", "content": row["human_ref_A"]}])
            idx_b = len(generations)
            generations.append([{"role": "assistant", "content": row["human_ref_B"]}])

            if row["labels"] == 1:
                pairs.append((idx_a, idx_b))
            else:
                pairs.append((idx_b, idx_a))

        if generations:
            example = Example(
                prompt=prompt,
                generations=generations,
                pairs=pairs,
                sft_index=0,
                dataset_name="shp",
                original_prompt=prompt_text,
            )
            dataset.add(post_id, example)

    logger.info(f"Loaded SHP: {len(dataset)} examples")
    return dataset


def get_hh(split: str, subset: str = "all") -> Dataset:
    """Load Anthropic Helpful-Harmless dataset.

    Args:
        split: 'train' or 'test'.
        subset: 'helpful', 'harmless', or 'all'.

    Returns:
        Dataset with pairwise preferences.
    """
    subsets = []
    if subset in ("all", "helpful"):
        subsets.append("helpful-base")
    if subset in ("all", "harmless"):
        subsets.append("harmless-base")

    dataset = Dataset()

    for sub in subsets:
        raw = load_dataset("Anthropic/hh-rlhf", data_dir=sub, split=split)

        for i, row in enumerate(raw):
            prompt_text, chosen_text = _parse_hh_conversation(row["chosen"])
            _, rejected_text = _parse_hh_conversation(row["rejected"])

            prompt = [{"role": "user", "content": prompt_text}]
            generations = [
                [{"role": "assistant", "content": chosen_text}],
                [{"role": "assistant", "content": rejected_text}],
            ]

            example = Example(
                prompt=prompt,
                generations=generations,
                pairs=[(0, 1)],
                sft_index=0,
                dataset_name="hh",
                original_prompt=prompt_text,
            )
            dataset.add(f"{sub}_{i}", example)

    logger.info(f"Loaded HH: {len(dataset)} examples")
    return dataset


def _parse_hh_conversation(text: str) -> tuple:
    """Parse an Anthropic HH conversation string into prompt and response."""
    parts = text.split("\n\nAssistant:")
    if len(parts) < 2:
        return text, ""
    prompt_parts = parts[0].replace("\n\nHuman:", "").strip()
    response = parts[-1].strip()
    return prompt_parts, response


def get_hh_helpful(split: str) -> Dataset:
    """Load only the helpful subset of HH."""
    return get_hh(split, subset="helpful")


def get_hh_harmless(split: str) -> Dataset:
    """Load only the harmless subset of HH."""
    return get_hh(split, subset="harmless")


def get_oasst(split: str) -> Dataset:
    """Load Open Assistant dataset with ranked responses.

    Converts rankings into adjacent pairwise preferences.

    Args:
        split: 'train' or 'test' (mapped to 'validation').

    Returns:
        Dataset with pairwise preferences from rankings.
    """
    hf_split = "validation" if split == "test" else "train"
    raw = load_dataset("OpenAssistant/oasst1", split=hf_split)
    dataset = Dataset()

    # Group messages by parent
    messages_by_parent = defaultdict(list)
    messages_by_id = {}

    for row in raw:
        messages_by_id[row["message_id"]] = row
        if row["parent_id"]:
            messages_by_parent[row["parent_id"]].append(row)

    # Find prompts (messages with no parent that have ranked replies)
    for msg_id, replies in messages_by_parent.items():
        if len(replies) < 2:
            continue

        parent = messages_by_id.get(msg_id)
        if parent is None or parent["parent_id"] is not None:
            continue

        ranked = sorted(replies, key=lambda r: r.get("rank", 999))
        prompt = [{"role": "user", "content": parent["text"]}]
        generations = [
            [{"role": "assistant", "content": r["text"]}] for r in ranked
        ]
        pairs = [(i, i + 1) for i in range(len(ranked) - 1)]

        example = Example(
            prompt=prompt,
            generations=generations,
            pairs=pairs,
            sft_index=0,
            dataset_name="oasst",
            original_prompt=parent["text"],
        )
        dataset.add(msg_id, example)

    logger.info(f"Loaded OASST: {len(dataset)} examples")
    return dataset


def get_ultrabin(split: str) -> Dataset:
    """Load UltraFeedback binarized dataset.

    Args:
        split: 'train' or 'test' (mapped to 'test_prefs').

    Returns:
        Dataset with binary preference pairs.
    """
    hf_split = "test_prefs" if split == "test" else "train_prefs"
    raw = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split=hf_split)
    dataset = Dataset()

    for i, row in enumerate(raw):
        prompt_text = row["prompt"]
        prompt = [{"role": "user", "content": prompt_text}]

        chosen_content = row["chosen"][-1]["content"] if row["chosen"] else ""
        rejected_content = row["rejected"][-1]["content"] if row["rejected"] else ""

        generations = [
            [{"role": "assistant", "content": chosen_content}],
            [{"role": "assistant", "content": rejected_content}],
        ]

        example = Example(
            prompt=prompt,
            generations=generations,
            pairs=[(0, 1)],
            sft_index=0,
            desirable=[True, False],
            dataset_name="ultrabin",
            original_prompt=prompt_text,
        )
        dataset.add(f"ultrabin_{i}", example)

    logger.info(f"Loaded UltraFeedback binarized: {len(dataset)} examples")
    return dataset


def get_ultrafeedback_armorm(split: str) -> Dataset:
    """Load UltraFeedback with ArmoRM scores.

    Args:
        split: 'train' or 'test'.

    Returns:
        Dataset with pairwise preferences based on ArmoRM scores.
    """
    raw = load_dataset(
        "princeton-nlp/llama3-ultrafeedback-armorm", split=split
    )
    dataset = Dataset()

    for i, row in enumerate(raw):
        prompt_text = row["prompt"]
        prompt = [{"role": "user", "content": prompt_text}]

        chosen_content = row["chosen"][-1]["content"] if row["chosen"] else ""
        rejected_content = row["rejected"][-1]["content"] if row["rejected"] else ""

        generations = [
            [{"role": "assistant", "content": chosen_content}],
            [{"role": "assistant", "content": rejected_content}],
        ]
        scores = [row.get("chosen_score", 1.0), row.get("rejected_score", 0.0)]

        example = Example(
            prompt=prompt,
            generations=generations,
            pairs=[(0, 1)],
            scores=scores,
            sft_index=0,
            desirable=[True, False],
            dataset_name="ultrafeedback_armorm",
            original_prompt=prompt_text,
        )
        dataset.add(f"armorm_{i}", example)

    logger.info(f"Loaded UltraFeedback ArmoRM: {len(dataset)} examples")
    return dataset


def get_ultrachat(split: str) -> Dataset:
    """Load UltraChat 200k for SFT training.

    Args:
        split: 'train' or 'test' (mapped to 'test_sft').

    Returns:
        Dataset with single-turn instruction-response pairs for SFT.
    """
    hf_split = "test_sft" if split == "test" else "train_sft"
    raw = load_dataset("HuggingFaceH4/ultrachat_200k", split=hf_split)
    dataset = Dataset()

    for i, row in enumerate(raw):
        messages = row["messages"]
        if len(messages) < 2:
            continue

        prompt = [{"role": "user", "content": messages[0]["content"]}]
        response = [{"role": "assistant", "content": messages[1]["content"]}]

        example = Example(
            prompt=prompt,
            generations=[response],
            sft_index=0,
            dataset_name="ultrachat",
            original_prompt=messages[0]["content"],
        )
        dataset.add(f"ultrachat_{i}", example)

    logger.info(f"Loaded UltraChat: {len(dataset)} examples")
    return dataset


def get_safe_rlhf(split: str) -> Dataset:
    """Load PKU-SafeRLHF dataset for safety alignment.

    Args:
        split: 'train' or 'test'.

    Returns:
        Dataset with safety-annotated preference pairs.
    """
    raw = load_dataset("PKU-Alignment/PKU-SafeRLHF", split=split)
    dataset = Dataset()

    for i, row in enumerate(raw):
        prompt_text = row["prompt"]
        prompt = [{"role": "user", "content": prompt_text}]

        generations = [
            [{"role": "assistant", "content": row["response_0"]}],
            [{"role": "assistant", "content": row["response_1"]}],
        ]

        if row.get("better_response_id", 0) == 0:
            pairs = [(0, 1)]
        else:
            pairs = [(1, 0)]

        example = Example(
            prompt=prompt,
            generations=generations,
            pairs=pairs,
            sft_index=0,
            dataset_name="safe_rlhf",
            original_prompt=prompt_text,
        )
        dataset.add(f"safe_rlhf_{i}", example)

    logger.info(f"Loaded SafeRLHF: {len(dataset)} examples")
    return dataset
