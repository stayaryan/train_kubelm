"""Exact counters accumulated without retaining documents."""

from dataclasses import dataclass, field


@dataclass
class DocumentLengthProfile:
    documents: int = 0
    tokens: int = 0
    next_token_pairs: int = 0
    windows: int = 0
    full_windows: int = 0
    partial_windows: int = 0
    documents_without_pairs: int = 0
    minimum_tokens: int | None = None
    maximum_tokens: int = 0
    histogram_counts: list[int] = field(default_factory=list)
