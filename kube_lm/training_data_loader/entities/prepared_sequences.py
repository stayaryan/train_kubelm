"""Versioned metadata for reusable sequence arrays, without I/O dependencies."""

from dataclasses import dataclass
import re
from typing import Literal

from .token_source_snapshot import TokenSourceSnapshot
from .token_sources import Split


PREPARED_FORMAT_VERSION = 1
PREPARED_TOKEN_DTYPE = "<u4"


@dataclass(frozen=True)
class PreparedSplit:
    split: Split
    file: str
    sequences: int
    final_valid_targets: int
    raw_tokens: int | None
    documents: int | None
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if self.split not in ("train", "validation"):
            raise ValueError("Invalid prepared split")
        if (
            not isinstance(self.file, str) or not self.file.startswith("processed-")
            or not self.file.endswith(".npy") or "/" in self.file or "\\" in self.file
        ):
            raise ValueError("Prepared filename must be a root-level processed- NumPy file")
        for name in ("sequences", "final_valid_targets", "size_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("raw_tokens", "documents"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or null for a sample")
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            raise ValueError("Invalid prepared-file SHA-256")


@dataclass(frozen=True)
class PreparedPublication:
    status: Literal["complete"]
    account_url: str
    container: str
    receipts: dict[str, str]

    def __post_init__(self) -> None:
        if self.status != "complete" or not self.account_url or not self.container:
            raise ValueError("Prepared publication is not complete")
        if not isinstance(self.receipts, dict) or any(
            not isinstance(name, str) or not isinstance(etag, str) or not etag
            for name, etag in self.receipts.items()
        ):
            raise ValueError("Prepared publication has invalid revision receipts")


@dataclass(frozen=True)
class PreparedManifest:
    format_version: int
    status: Literal["complete", "sample"]
    created_at: str
    context_length: int
    token_dtype: str
    encoding_name: str
    tiktoken_version: str
    eos_token: str
    eos_token_id: int
    pad_token_id: int
    max_token_id: int
    sources: tuple[TokenSourceSnapshot, ...]
    splits: dict[str, PreparedSplit]
    publication: PreparedPublication | None = None

    def __post_init__(self) -> None:
        if type(self.format_version) is not int or self.format_version != PREPARED_FORMAT_VERSION:
            raise ValueError("Unsupported prepared-data format")
        if self.status not in ("complete", "sample") or self.token_dtype != PREPARED_TOKEN_DTYPE:
            raise ValueError("Invalid prepared-data status or dtype")
        if type(self.context_length) is not int or self.context_length <= 0:
            raise ValueError("Prepared context length must be positive")
        for name in ("created_at", "encoding_name", "tiktoken_version", "eos_token"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("eos_token_id", "pad_token_id", "max_token_id"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**32:
                raise ValueError(f"{name} must fit in uint32")
        if max(self.eos_token_id, self.pad_token_id) > self.max_token_id:
            raise ValueError("Prepared special/padding ID exceeds the vocabulary range")
        if not self.sources or not isinstance(self.sources, tuple) or any(
            not isinstance(source, TokenSourceSnapshot) for source in self.sources
        ):
            raise ValueError("Prepared data requires source revision snapshots")
        if set(self.splits) != {"train", "validation"}:
            raise ValueError("Prepared data must have separate train and validation files")
        if len({item.file for item in self.splits.values()}) != len(self.splits):
            raise ValueError("Prepared split files must be distinct")
        for name, item in self.splits.items():
            if item.split != name or item.final_valid_targets > self.context_length:
                raise ValueError("Prepared split or final-tail length is inconsistent")
            if self.status == "complete":
                if item.raw_tokens is None or item.documents is None:
                    raise ValueError("Complete prepared data requires exact raw counts")
                if item.raw_tokens < item.documents:
                    raise ValueError("Prepared raw-token count is smaller than its document count")
                pairs = (item.sequences - 1) * self.context_length + item.final_valid_targets
                if pairs != item.raw_tokens + item.documents - 1:
                    raise ValueError("Prepared sequence counts disagree with the EOS-packed stream")
        if self.publication is not None:
            if self.status != "complete" or set(self.publication.receipts) != {
                item.file for item in self.splits.values()
            }:
                raise ValueError("Publication receipts do not match complete split files")
