"""Bound and validate document token arrays without logging their contents."""

from collections.abc import Iterator
from io import BufferedReader
import json

from data_engineering.sources import InspectionError

from ..entities.token_sources import TokenizerIdentity


def read_jsonl_token_documents(
    stream: BufferedReader,
    source_name: str,
    tokenizer: TokenizerIdentity,
    *,
    max_line_bytes: int,
    expected_documents: int | None = None,
) -> Iterator[list[int]]:
    count = 0
    while row := stream.readline(max_line_bytes + 1):
        location = f"{source_name}: line {count + 1}"
        if len(row) > max_line_bytes:
            raise InspectionError(f"{location}: token record exceeds the line limit")
        try:
            tokens = json.loads(row)
        except (ValueError, UnicodeError, RecursionError):
            raise InspectionError(f"{location}: malformed token-ID JSON") from None
        if not isinstance(tokens, list) or not tokens:
            raise InspectionError(f"{location}: expected a nonempty token-ID array")
        if any(type(token) is not int or token not in tokenizer.valid_token_ids for token in tokens):
            raise InspectionError(f"{location}: invalid or incompatible token ID")
        count += 1
        if expected_documents is not None and count > expected_documents:
            raise InspectionError(f"{source_name}: document count exceeds the checkpoint")
        yield tokens
    if count == 0:
        raise InspectionError(f"{source_name}: no token documents")
    if expected_documents is not None and count != expected_documents:
        raise InspectionError(f"{source_name}: document count disagrees with the checkpoint")
