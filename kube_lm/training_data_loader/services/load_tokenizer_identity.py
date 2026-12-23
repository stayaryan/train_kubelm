"""Inspect the existing tokenizer vocabulary; never tokenize the corpus here."""

from importlib.metadata import version

import tiktoken

from ..entities.token_sources import TokenizerIdentity


def load_tokenizer_identity(
    encoding_name: str, eos_token: str | None = None,
) -> TokenizerIdentity:
    encoding = tiktoken.get_encoding(encoding_name)
    if eos_token is not None and eos_token not in encoding.special_tokens_set:
        raise ValueError("Configured EOS must be an existing special token of the encoding")
    ordinary_ids = (
        encoding.encode_single_token(token) for token in encoding.token_byte_values()
    )
    special_ids = (
        encoding.encode_single_token(token) for token in encoding.special_tokens_set
    )
    return TokenizerIdentity(
        encoding.name, version("tiktoken"), frozenset((*ordinary_ids, *special_ids)),
        encoding.encode_single_token(eos_token) if eos_token is not None else None,
    )
