"""Read synthetic fixtures or explicitly supplied local token-ID files."""

from collections.abc import Generator
from io import BufferedReader

from data_engineering.sources import InspectionError, open_local_source

from ..entities.loader_config import LoaderConfig
from ..entities.token_source_snapshot import TokenSourceSnapshot
from ..entities.token_sources import LocalTokenSource, Split, TokenizerIdentity
from .read_jsonl_token_documents import read_jsonl_token_documents


class LocalTokenDocumentRepository:
    def __init__(self, source: LocalTokenSource, config: LoaderConfig) -> None:
        self.source = source
        self.config = config
        self._snapshot: TokenSourceSnapshot | None = None

    @property
    def split(self) -> Split:
        return self.source.split

    @property
    def snapshot(self) -> TokenSourceSnapshot | None:
        return self._snapshot

    def read_documents(self, tokenizer: TokenizerIdentity) -> Generator[list[int], None, None]:
        stat = self.source.path.stat()
        snapshot = TokenSourceSnapshot(
            str(self.source.path), self.source.split, "local",
            stat.st_size, str(stat.st_mtime_ns), None,
        )
        if self._snapshot is not None and snapshot != self._snapshot:
            raise InspectionError("Local token source changed between reads")
        self._snapshot = snapshot
        with (
            open_local_source(self.source.path, self.config.max_read_bytes) as opened,
            BufferedReader(opened[0]) as stream,
        ):
            yield from read_jsonl_token_documents(
                stream, str(self.source.path), tokenizer,
                max_line_bytes=self.config.max_line_bytes,
            )
