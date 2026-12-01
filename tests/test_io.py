"""Test I/O utilities."""

import json
import tempfile
from pathlib import Path

from common.io import read_jsonl, write_jsonl, append_jsonl, count_jsonl


def test_write_read_jsonl():
    """Test writing and reading JSONL files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.jsonl"
        data = [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}]

        write_jsonl(str(path), data)
        read_data = list(read_jsonl(str(path)))

        assert len(read_data) == len(data)
        assert read_data[0]["text"] == "hello"


def test_append_jsonl():
    """Test appending to JSONL files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "test.jsonl"

        append_jsonl(str(path), {"id": 1})
        append_jsonl(str(path), {"id": 2})

        assert count_jsonl(str(path)) == 2
