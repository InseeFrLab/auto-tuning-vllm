"""Generate and reuse the finite synthetic dataset for trace replay prewarm."""

import argparse
import fcntl
import json
from hashlib import sha256
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from random import Random
from typing import Any

_PREWARM_SEED = 42  # GuideLLM's default benchmark seed.


def prewarm_dataset_path(
    cache_dir: Path,
    study_name: str,
    tokenizer: dict[str, Any],
    data: dict[str, Any],
    samples: int,
) -> Path:
    """Key the generated rows by the study and their effective inputs."""
    tokenizer_path = Path(tokenizer["model"]).expanduser()
    local_files = {}
    if tokenizer_path.is_dir():
        for path in tokenizer_path.iterdir():
            if path.is_file():
                stat = path.stat()
                local_files[path.name] = (stat.st_size, stat.st_mtime_ns)

    inputs = {
        "study": study_name,
        "tokenizer": tokenizer,
        "local_tokenizer_files": local_files,
        "data": data,
        "samples": samples,
        "seed": _PREWARM_SEED,
        "guidellm_version": version("guidellm"),
    }
    digest = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return cache_dir / f"{digest}.jsonl"


def _synthetic_rows(tokenizer: dict[str, Any], data: dict[str, Any]):
    from guidellm.data.deserializers import DatasetDeserializerFactory
    from guidellm.data.schemas import DataArgs, DataTokenizerArgs
    from guidellm.data.tokenizers import TokenizerRegistry

    return DatasetDeserializerFactory.deserialize(
        config=DataArgs.model_validate(data),
        processor_factory=TokenizerRegistry.create(
            DataTokenizerArgs.model_validate(tokenizer)
        ),
        random_seed=Random(_PREWARM_SEED).getrandbits(32),
    )


def prepare_prewarm_dataset(
    path: Path, tokenizer: dict[str, Any], data: dict[str, Any], samples: int
) -> None:
    """Publish the dataset atomically, sharing generation across local trials."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return

        pending = path.with_suffix(".tmp")
        try:
            count = 0
            with pending.open("w", encoding="utf-8") as output:
                for count, row in enumerate(
                    islice(_synthetic_rows(tokenizer, data), samples), start=1
                ):
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
            if count != samples:
                raise RuntimeError(f"Expected {samples} prewarm rows, got {count}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("tokenizer", type=json.loads)
    parser.add_argument("data", type=json.loads)
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    prepare_prewarm_dataset(args.path, args.tokenizer, args.data, args.samples)


if __name__ == "__main__":
    main()
