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
