"""Non-secret provenance for a revision-pinned token source."""

from dataclasses import dataclass
from typing import Literal

from .token_sources import Split


@dataclass(frozen=True)
class TokenSourceSnapshot:
    name: str
    split: Split
    kind: Literal["azure", "local"]
    size_bytes: int
    revision: str
    expected_documents: int | None

    def __post_init__(self) -> None:
        if self.split not in ("train", "validation") or self.kind not in ("azure", "local"):
            raise ValueError("Invalid token-source snapshot kind or split")
        if not isinstance(self.name, str) or not self.name or not isinstance(self.revision, str) or not self.revision:
            raise ValueError("Token-source snapshot requires a name and revision")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise ValueError("Token-source snapshot size must be a nonnegative integer")
        if self.expected_documents is not None and (
            type(self.expected_documents) is not int or self.expected_documents < 0
        ):
            raise ValueError("Token-source snapshot count must be nonnegative or null")
