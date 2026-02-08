"""
Reward model wrapper for Bradley-Terry scoring.

Wraps AutoModelForSequenceClassification to enforce the correct number of
output labels and provide a consistent interface for reward scoring.
"""

import logging
from typing import Any, Optional

import torch
from transformers import AutoModelForSequenceClassification, PretrainedConfig

logger = logging.getLogger(__name__)


class AutoModelForBradleyTerry:
    """Wrapper around AutoModelForSequenceClassification for reward modeling.

    Forces num_labels=2 for binary classification (chosen vs rejected).
    The reward score for a response is the logit for label 1 minus label 0.

    Example:
        >>> model = AutoModelForBradleyTerry.from_pretrained("path/to/model")
        >>> outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        >>> scores = outputs.logits[:, 1] - outputs.logits[:, 0]
    """

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        **kwargs: Any,
    ) -> AutoModelForSequenceClassification:
        """Load a sequence classification model with num_labels=2.

        Args:
            pretrained_model_name_or_path: HuggingFace model ID or local path.
            **kwargs: Additional arguments for from_pretrained.

        Returns:
            AutoModelForSequenceClassification configured for Bradley-Terry.
        """
        kwargs["num_labels"] = 2
        model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            **kwargs,
        )
        logger.info(
            f"Loaded Bradley-Terry reward model from {pretrained_model_name_or_path}"
        )
        return model
