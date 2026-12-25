"""Separate storage contracts for immutable publication and verified caching."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from ..entities.prepared_sequences import PreparedSplit


class PreparedArtifactPublisher(Protocol):
    def check_destinations(self, names: Sequence[str]) -> None:
        ...

    def upload_file(self, path: Path, expected: PreparedSplit) -> str:
        ...

    def upload_manifest(self, name: str, payload: bytes) -> None:
        ...


class PreparedArtifactDownloader(Protocol):
    def read_manifest(self, name: str, max_bytes: int) -> bytes:
        ...

    def download_file(self, directory: Path, expected: PreparedSplit, etag: str) -> None:
        ...
