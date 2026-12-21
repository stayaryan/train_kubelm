"""Encode document text with a fixed tiktoken vocabulary."""

from collections.abc import Iterable, Iterator

import tiktoken


def encode_text_with_tiktoken(
    documents: Iterable[str], *, encoding_name: str,
) -> Iterator[list[int]]:
    """Load one named encoding and yield one list of token IDs per document."""
    encoding = tiktoken.get_encoding(encoding_name)
    for text in documents:
        yield encoding.encode_ordinary(text)
