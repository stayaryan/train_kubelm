"""Write local token-ID samples, with one JSON array per document."""

from collections.abc import Iterable
import json
from pathlib import Path


def serialize_document_token_ids(token_ids: list[int]) -> bytes:
    return (json.dumps(token_ids, separators=(",", ":")) + "\n").encode("ascii")


def write_document_token_ids(
    documents: Iterable[list[int]], output_path: Path,
) -> None:
    """Write a new JSONL sample without overwriting an existing file."""
    output = output_path.open("xb")
    complete = False
    try:
        with output:
            for token_ids in documents:
                output.write(serialize_document_token_ids(token_ids))
        complete = True
    finally:
        if not complete:
            output_path.unlink(missing_ok=True)
