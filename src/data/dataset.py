"""
Core data structures for the alignment pipeline.

Defines the Example and Dataset classes used throughout the training process
to represent prompts, generations, preferences, and feedback signals.
"""

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Example:
    """A single training example with prompt, generations, and feedback signals.

    Args:
        prompt: List of conversation turns, each a dict with 'role' and 'content'.
        generations: List of candidate responses, each a list of turns.
        sft_index: Index of the generation to use for SFT (best response).
        scores: Numeric quality scores for each generation.
        pairs: List of (preferred_idx, dispreferred_idx) tuples for pairwise feedback.
        desirable: Boolean labels for each generation (True = desirable).
        dataset_name: Name of the source dataset.
        original_prompt: Raw prompt string before formatting.
    """

    prompt: List[Dict[str, str]] = field(default_factory=list)
    generations: List[List[Dict[str, str]]] = field(default_factory=list)
    sft_index: int = 0
    scores: List[float] = field(default_factory=list)
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    desirable: List[bool] = field(default_factory=list)
    dataset_name: str = ""
    original_prompt: str = ""

    @property
    def prompt_id(self) -> str:
        """Generate a unique ID from the prompt content."""
        content = str(self.prompt)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def remove_extra_spaces(self) -> None:
        """Normalize whitespace in prompt and generation text."""
        for turn in self.prompt:
            turn["content"] = " ".join(turn["content"].split())
        for gen in self.generations:
            for turn in gen:
                turn["content"] = " ".join(turn["content"].split())

    @property
    def n_generations(self) -> int:
        """Number of candidate generations."""
        return len(self.generations)

    def __repr__(self) -> str:
        prompt_preview = self.prompt[0]["content"][:50] if self.prompt else "<empty>"
        return (
            f"Example(prompt='{prompt_preview}...', "
            f"n_generations={self.n_generations}, "
            f"n_pairs={len(self.pairs)}, "
            f"dataset='{self.dataset_name}')"
        )


class Dataset:
    """A collection of Examples keyed by prompt string.

    Args:
        examples: Dictionary mapping prompt strings to Example objects.
    """

    def __init__(self, examples: Optional[Dict[str, "Example"]] = None):
        self.examples: Dict[str, Example] = examples or {}

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, key: str) -> Example:
        return self.examples[key]

    def __iter__(self):
        return iter(self.examples.values())

    def __contains__(self, key: str) -> bool:
        return key in self.examples

    def add(self, key: str, example: Example) -> None:
        """Add an example to the dataset."""
        self.examples[key] = example

    def keys(self):
        return self.examples.keys()

    def values(self):
        return self.examples.values()

    def items(self):
        return self.examples.items()
