"""Tests for data loading and dataset structures."""

import json
import os
import tempfile

import pytest

from src.data.dataset import Example, Dataset


class TestExample:
    """Tests for the Example dataclass."""

    def test_create_example(self):
        ex = Example(
            prompt=[{"role": "user", "content": "Hello"}],
            generations=[[{"role": "assistant", "content": "Hi there!"}]],
            dataset_name="test",
        )
        assert ex.n_generations == 1
        assert ex.prompt_id is not None
        assert len(ex.prompt_id) == 16

    def test_prompt_id_is_deterministic(self):
        prompt = [{"role": "user", "content": "Hello"}]
        ex1 = Example(prompt=prompt)
        ex2 = Example(prompt=prompt)
        assert ex1.prompt_id == ex2.prompt_id

    def test_prompt_id_differs_for_different_prompts(self):
        ex1 = Example(prompt=[{"role": "user", "content": "Hello"}])
        ex2 = Example(prompt=[{"role": "user", "content": "Goodbye"}])
        assert ex1.prompt_id != ex2.prompt_id

    def test_remove_extra_spaces(self):
        ex = Example(
            prompt=[{"role": "user", "content": "Hello   world"}],
            generations=[[{"role": "assistant", "content": "Hi   there"}]],
        )
        ex.remove_extra_spaces()
        assert ex.prompt[0]["content"] == "Hello world"
        assert ex.generations[0][0]["content"] == "Hi there"


class TestDataset:
    """Tests for the Dataset collection class."""

    def test_create_empty_dataset(self):
        ds = Dataset()
        assert len(ds) == 0

    def test_add_and_retrieve(self):
        ds = Dataset()
        ex = Example(prompt=[{"role": "user", "content": "Test"}])
        ds.add("key1", ex)
        assert len(ds) == 1
        assert ds["key1"] is ex

    def test_iteration(self):
        ds = Dataset()
        for i in range(5):
            ds.add(f"key_{i}", Example(prompt=[{"role": "user", "content": f"Test {i}"}]))
        examples = list(ds)
        assert len(examples) == 5

    def test_contains(self):
        ds = Dataset()
        ds.add("exists", Example())
        assert "exists" in ds
        assert "missing" not in ds


class TestFeedbackLoading:
    """Tests for loading feedback data from JSON files."""

    def test_load_binary_feedback(self):
        from src.data.loaders import get_feedback

        data = [
            {
                "prompt": [{"role": "user", "content": "Q1"}],
                "output": [{"role": "assistant", "content": "A1"}],
                "label": 1,
                "reward": 0.5,
                "type": "binary_feedback",
                "split": "train",
            },
            {
                "prompt": [{"role": "user", "content": "Q1"}],
                "output": [{"role": "assistant", "content": "A2"}],
                "label": 0,
                "reward": -0.3,
                "type": "binary_feedback",
                "split": "train",
            },
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            ds = get_feedback(path, "train")
            assert len(ds) >= 1
            for example in ds:
                assert len(example.generations) == 2
                assert len(example.desirable) == 2
        finally:
            os.unlink(path)

    def test_load_pairwise_feedback(self):
        from src.data.loaders import get_feedback

        data = [
            {
                "prompt": [{"role": "user", "content": "Q1"}],
                "output_A": [{"role": "assistant", "content": "Good answer"}],
                "output_B": [{"role": "assistant", "content": "Bad answer"}],
                "label": 0,
                "reward_A": 0.9,
                "reward_B": -0.5,
                "reward_difference": 1.4,
                "type": "pairwise_feedback",
                "split": "train",
            },
        ]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            path = f.name

        try:
            ds = get_feedback(path, "train")
            assert len(ds) == 1
            for example in ds:
                assert len(example.generations) == 2
                assert len(example.pairs) == 1
        finally:
            os.unlink(path)
