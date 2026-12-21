"""Yield one document's text at a time from local or Azure pretraining JSONL."""

from collections.abc import Iterator
from contextlib import contextmanager
from io import BufferedReader
import json
from pathlib import Path
from typing import Literal

from data_engineering.sources import InspectionError, MIB, open_azure_source, open_local_source


def _reject_json_constant(value: str) -> None:
    raise ValueError("Nonstandard JSON numeric constant")


def iter_pretraining_jsonl_text(
    stream: BufferedReader, location: str, expected_split: str,
    max_line_bytes: int = 16 * MIB, *, preceding_lines: int = 0,
) -> Iterator[tuple[int, str]]:
    """Yield (next input byte offset, text) from the stream's current position."""
    line_number = preceding_lines
    while line := stream.readline(max_line_bytes + 1):
        line_number += 1
        where = f"{location}, line {line_number}"
        if len(line) > max_line_bytes:
            raise InspectionError(f"{where}: JSONL record exceeds the byte limit")
        try:
            record = json.loads(line.decode("utf-8"), parse_constant=_reject_json_constant)
        except UnicodeDecodeError:
            raise InspectionError(f"{where}: invalid UTF-8") from None
        except (ValueError, RecursionError):
            raise InspectionError(f"{where}: invalid JSON") from None
        if not isinstance(record, dict):
            raise InspectionError(f"{where}: expected a JSON object")
        if record.get("split") != expected_split:
            raise InspectionError(f"{where}: expected split {expected_split!r}")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise InspectionError(f"{where}: expected a nonempty text string")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise InspectionError(f"{where}: text contains invalid Unicode") from None
        yield stream.tell(), text


@contextmanager
def open_pretraining_jsonl_text(
    *,
    expected_split: Literal["train", "validation"],
    read_budget_bytes: int,
    local_path: Path | None = None,
    blob_name: str | None = None,
    subscription: str | None = None,
    max_line_bytes: int = 16 * MIB,
) -> Iterator[Iterator[str]]:
    """Open one split file; consume the returned iterator inside the with block."""
    if expected_split not in ("train", "validation"):
        raise InspectionError("Expected split must be train or validation")
    if read_budget_bytes <= 0 or max_line_bytes <= 0:
        raise InspectionError("Read budget and JSONL record byte limit must be positive")
    if (local_path is None) == (blob_name is None):
        raise InspectionError("Specify exactly one local path or Azure blob name")
    if local_path is not None:
        opened = open_local_source(local_path, read_budget_bytes)
    else:
        if (
            blob_name is None
            or not blob_name.startswith("processed-")
            or not blob_name.endswith(".jsonl")
            or "/" in blob_name
            or "\\" in blob_name
        ):
            raise InspectionError("Expected a root-level processed-*.jsonl blob name")
        opened = open_azure_source("pretraining-data", blob_name, read_budget_bytes, subscription)

    with opened as (source, metadata), BufferedReader(source) as stream:
        yield (
            text for _, text in
            iter_pretraining_jsonl_text(stream, metadata["source"], expected_split, max_line_bytes)
        )
