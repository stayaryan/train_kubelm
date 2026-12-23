"""Storage-independent contract consumed by the batching service."""

from collections.abc import Generator
from typing import Protocol

from ..entities.token_sources import Split, TokenizerIdentity
from ..entities.token_source_snapshot import TokenSourceSnapshot


class TokenDocumentRepository(Protocol):
    @property
    def split(self) -> Split:
        ...

    @property
    def snapshot(self) -> TokenSourceSnapshot | None:
        ...

    def read_documents(self, tokenizer: TokenizerIdentity) -> Generator[list[int], None, None]:
        ...
