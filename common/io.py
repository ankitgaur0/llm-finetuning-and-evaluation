"""I/O utilities for reading/writing JSONL files."""

import json
from collections.abc import Generator
from pathlib import Path


def read_jsonl(path: str, limit: int | None = None) -> Generator[dict, None, None]:
    """Read JSONL file line by line."""
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str, data: list[dict], mode: str = "w") -> None:
    """Write list of dicts to JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        for item in data:
            f.write(json.dumps(item) + "\n")


def append_jsonl(path: str, data: dict) -> None:
    """Append single dict to JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(data) + "\n")


def count_jsonl(path: str) -> int:
    """Count lines in JSONL file."""
    with open(path) as f:
        return sum(1 for _ in f if _.strip())
