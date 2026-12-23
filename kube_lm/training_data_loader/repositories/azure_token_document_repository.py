"""Read completed token blobs using bounded, revision-pinned ranges."""

from collections.abc import Generator
from contextlib import nullcontext
from io import BufferedReader
import json

from azure.core import MatchConditions
from azure.core.credentials import TokenCredential
from azure.storage.blob import BlobClient, BlobProperties, BlobType

from data_engineering.sources import InspectionError, RangeReader, open_azure_credential

from ..entities.loader_config import LoaderConfig
from ..entities.token_source_snapshot import TokenSourceSnapshot
from ..entities.token_sources import AzureTokenSource, Split, TokenizerIdentity
from .read_jsonl_token_documents import read_jsonl_token_documents


def verify_completed_token_blob(
    properties: BlobProperties, source: AzureTokenSource, tokenizer: TokenizerIdentity,
) -> int:
    if properties.blob_type != BlobType.APPENDBLOB:
        raise InspectionError("Token source is not a BPE append blob")
    try:
        checkpoint = json.loads(properties.metadata["tokenization_checkpoint"])
        identity = checkpoint["identity"]
        progress = checkpoint["progress"]
        expected_input = source.blob_name.removesuffix("-token-ids.jsonl") + ".jsonl"
        if (
            type(checkpoint["version"]) is not int or checkpoint["version"] != 1
            or checkpoint["complete"] is not True or checkpoint["pending"] is not None
            or identity["input_blob"] != expected_input or identity["split"] != source.split
            or identity["encoding"] != tokenizer.encoding_name
            or identity["tiktoken_version"] != tokenizer.tiktoken_version
            or not isinstance(identity["etag"], str) or not identity["etag"]
            or type(identity["size"]) is not int or identity["size"] < 0
            or any(
                type(progress[key]) is not int or progress[key] < 0
                for key in ("input_bytes", "output_bytes", "documents")
            )
            or progress["input_bytes"] != identity["size"]
            or progress["output_bytes"] != properties.size
        ):
            raise ValueError("Incompatible checkpoint")
    except (KeyError, TypeError, ValueError):
        raise InspectionError(
            "Token blob checkpoint is incomplete, malformed, or incompatible with "
            "the requested source, split, tokenizer version, or blob length"
        ) from None
    return progress["documents"]


class AzureTokenDocumentRepository:
    def __init__(
        self, source: AzureTokenSource, config: LoaderConfig, *,
        credential: TokenCredential | None = None,
    ) -> None:
        if source.split not in ("train", "validation"):
            raise ValueError("Split must be train or validation")
        allowed_blobs = config.train_blobs if source.split == "train" else config.validation_blobs
        if source.blob_name not in allowed_blobs:
            raise ValueError("Blob does not belong to the configured split")
        self.source = source
        self.config = config
        self.credential = credential
        self._snapshot: TokenSourceSnapshot | None = None

    @property
    def split(self) -> Split:
        return self.source.split

    @property
    def snapshot(self) -> TokenSourceSnapshot | None:
        return self._snapshot

    def read_documents(self, tokenizer: TokenizerIdentity) -> Generator[list[int], None, None]:
        credentials = (
            open_azure_credential(self.config.subscription)
            if self.credential is None else nullcontext(self.credential)
        )
        with credentials as credential, BlobClient(
            account_url=self.config.account_url,
            container_name=self.config.container,
            blob_name=self.source.blob_name,
            credential=credential,
            logging_enable=False,
        ) as client:
            properties = client.get_blob_properties()
            document_count = verify_completed_token_blob(properties, self.source, tokenizer)
            snapshot = TokenSourceSnapshot(
                self.source.blob_name, self.source.split, "azure",
                properties.size, properties.etag, document_count,
            )
            if self._snapshot is not None and snapshot != self._snapshot:
                raise InspectionError("Token blob revision changed between reads")
            self._snapshot = snapshot

            def fetch(offset: int, length: int) -> bytes:
                return client.download_blob(
                    offset=offset, length=length, etag=properties.etag,
                    match_condition=MatchConditions.IfNotModified,
                    max_concurrency=1,
                ).readall()

            with (
                RangeReader(properties.size, fetch, self.config.max_read_bytes) as raw,
                BufferedReader(raw) as stream,
            ):
                yield from read_jsonl_token_documents(
                    stream, self.source.blob_name, tokenizer,
                    max_line_bytes=self.config.max_line_bytes,
                    expected_documents=document_count,
                )
