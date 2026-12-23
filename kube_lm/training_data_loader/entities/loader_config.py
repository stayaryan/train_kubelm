"""Validated loader settings, independent of JSON, Azure and PyTorch."""

from dataclasses import dataclass
from urllib.parse import urlparse
from typing import Literal


@dataclass(frozen=True)
class LoaderConfig:
    context_length: int
    batch_size: int
    encoding_name: str
    sequence_mode: Literal["packed", "document"]
    eos_token: str
    pad_token_id: int
    ignore_index: int
    max_line_bytes: int
    max_read_bytes: int
    pin_memory: bool
    account_url: str
    container: str
    subscription: str
    train_blobs: tuple[str, ...]
    validation_blobs: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("context_length", "batch_size", "max_line_bytes", "max_read_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.pad_token_id) is not int or self.pad_token_id < 0:
            raise ValueError("pad_token_id must be a nonnegative integer")
        if type(self.ignore_index) is not int or self.ignore_index >= 0:
            raise ValueError("ignore_index must be negative and outside the token vocabulary")
        if type(self.pin_memory) is not bool:
            raise ValueError("pin_memory must be a boolean")
        if self.sequence_mode not in ("packed", "document"):
            raise ValueError("sequence_mode must be packed or document")
        for name in ("encoding_name", "eos_token", "account_url", "container", "subscription"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        url = urlparse(self.account_url)
        if (
            url.scheme != "https" or not url.netloc or url.username or url.password
            or url.query or url.fragment or url.path not in ("", "/")
        ):
            raise ValueError("account_url must be an HTTPS account URL without credentials")
        if "/" in self.container or "\\" in self.container:
            raise ValueError("container must be a container name, not a path")
        for split, names in (("train", self.train_blobs), ("validation", self.validation_blobs)):
            if not isinstance(names, tuple) or not names:
                raise ValueError(f"{split}_blobs must be a nonempty tuple")
            for name in names:
                if (
                    not isinstance(name, str) or not name.startswith("processed-")
                    or not name.endswith(f"-{split}-token-ids.jsonl")
                    or "/" in name or "\\" in name
                ):
                    raise ValueError(f"Invalid root-level {split} token blob name")
            if len(set(names)) != len(names):
                raise ValueError(f"Duplicate {split} blobs are not allowed")
