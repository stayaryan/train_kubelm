"""Source descriptions and tokenizer identity, without storage dependencies."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


Split = Literal["train", "validation"]


@dataclass(frozen=True)
class LocalTokenSource:
    path: Path
    split: Split


@dataclass(frozen=True)
class AzureTokenSource:
    blob_name: str
    split: Split


@dataclass(frozen=True)
class TokenizerIdentity:
    encoding_name: str
    tiktoken_version: str
    valid_token_ids: frozenset[int]
    eos_token_id: int | None = None
