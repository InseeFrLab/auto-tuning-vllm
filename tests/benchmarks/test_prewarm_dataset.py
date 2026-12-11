"""Tests for the persisted trace replay prewarm dataset."""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from auto_tune_vllm.benchmarks import _prewarm_dataset as prewarm_dataset


def test_prepare_prewarm_dataset_generates_once_for_concurrent_trials(
    tmp_path, monkeypatch
):
    path = tmp_path / "prewarm_datasets" / "prewarm.jsonl"
    rows = [
        {"prompt_0": "Écris un test.", "output_tokens_count_0": 64},
        {"prompt_0": "Explain the result.", "output_tokens_count_0": 32},
    ]
    generate = Mock(return_value=rows)
    monkeypatch.setattr(prewarm_dataset, "_synthetic_rows", generate)

    with ThreadPoolExecutor(max_workers=2) as executor:
        writes = [
            executor.submit(prewarm_dataset.prepare_prewarm_dataset, path, {}, {}, 2)
            for _ in range(2)
        ]
        for write in writes:
            write.result()

    assert [json.loads(line) for line in path.read_text().splitlines()] == rows
    generate.assert_called_once_with({}, {})


def test_failed_preparation_leaves_no_dataset_to_reuse(tmp_path, monkeypatch):
    path = tmp_path / "prewarm.jsonl"
    generate = Mock(return_value=[{"prompt_0": "First request"}])
    monkeypatch.setattr(prewarm_dataset, "_synthetic_rows", generate)

    with pytest.raises(RuntimeError, match="Expected 2 prewarm rows, got 1"):
        prewarm_dataset.prepare_prewarm_dataset(path, {}, {}, 2)

    assert not path.exists()
    assert not path.with_suffix(".tmp").exists()
    generate.return_value.append({"prompt_0": "Second request"})
    prewarm_dataset.prepare_prewarm_dataset(path, {}, {}, 2)
    assert len(path.read_text().splitlines()) == 2


def test_prewarm_dataset_path_includes_study_and_generation_inputs(tmp_path):
    tokenizer = {"model": str(tmp_path / "tokenizer")}
    tokenizer_file = tmp_path / "tokenizer" / "tokenizer.json"
    tokenizer_file.parent.mkdir()
    tokenizer_file.write_text("original tokenizer")
    data = {"prompt_tokens": 30}
    path = prewarm_dataset.prewarm_dataset_path(tmp_path, "study", tokenizer, data, 32)
    assert path == prewarm_dataset.prewarm_dataset_path(
        tmp_path, "study", tokenizer, data, 32
    )
    assert path != prewarm_dataset.prewarm_dataset_path(
        tmp_path, "other-study", tokenizer, data, 32
    )
    assert path != prewarm_dataset.prewarm_dataset_path(
        tmp_path, "study", tokenizer, {"prompt_tokens": 40}, 32
    )
    assert path != prewarm_dataset.prewarm_dataset_path(
        tmp_path, "study", tokenizer, data, 64
    )
    tokenizer_file.write_text("new tokenizer")
    assert path != prewarm_dataset.prewarm_dataset_path(
        tmp_path, "study", tokenizer, data, 32
    )
