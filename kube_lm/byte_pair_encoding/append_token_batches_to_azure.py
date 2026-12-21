"""Append token-ID batches using a lease and a recoverable Azure checkpoint."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from time import monotonic

from azure.core import MatchConditions
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobClient, BlobLeaseClient, BlobType, ContentSettings

from data_engineering.sources import InspectionError, MIB


MAX_BATCH_BYTES = 4 * MIB
MAX_BLOCKS = 50_000
CHECKPOINT_KEY = "tokenization_checkpoint"


@dataclass(frozen=True)
class Progress:
    input_bytes: int = 0
    output_bytes: int = 0
    documents: int = 0


@dataclass(frozen=True)
class PendingBatch:
    end: Progress
    sha256: str


class AppendTokenBatches:
    def __init__(self, blob: BlobClient, input_identity: dict[str, str | int]) -> None:
        self.blob = blob
        self.identity = input_identity
        self.progress = Progress()
        self.complete = False

    def _metadata(
        self, progress: Progress, pending: PendingBatch | None = None, *, complete: bool = False,
    ) -> dict[str, str]:
        return {CHECKPOINT_KEY: json.dumps({
            "version": 1,
            "identity": self.identity,
            "progress": asdict(progress),
            "pending": asdict(pending) if pending is not None else None,
            "complete": complete,
        }, separators=(",", ":"))}

    def ensure_blob(self) -> None:
        try:
            self.blob.get_blob_properties()
        except ResourceNotFoundError:
            self.blob.create_append_blob(
                metadata=self._metadata(self.progress),
                content_settings=ContentSettings(content_type="application/x-ndjson"),
                match_condition=MatchConditions.IfMissing,
            )

    def recover(self, lease: BlobLeaseClient) -> None:
        """Call once after taking the lease; verify or clear any pending append."""
        self.lease = lease
        self.renewed_at = monotonic()
        properties = self.blob.get_blob_properties(lease=self.lease)
        if properties.blob_type != BlobType.APPENDBLOB:
            raise InspectionError("Output is not an append blob")
        try:
            state = json.loads(properties.metadata[CHECKPOINT_KEY])
            if state["version"] != 1 or state["identity"] != self.identity:
                raise InspectionError("Output checkpoint belongs to a different input or tokenizer")
            progress = Progress(**state["progress"])
            complete = state["complete"]
            pending_data = state["pending"]
            pending = (
                PendingBatch(Progress(**pending_data["end"]), pending_data["sha256"])
                if pending_data is not None else None
            )
            if (
                not self._valid_progress(progress) or type(complete) is not bool
                or (complete and (pending is not None or progress.input_bytes != self.identity["size"]))
                or (pending is not None and not self._valid_batch(progress, pending.end))
                or (pending is not None and (
                    not isinstance(pending.sha256, str) or len(pending.sha256) != 64
                ))
            ):
                raise ValueError("Invalid checkpoint state")
        except (KeyError, TypeError, ValueError):
            raise InspectionError("Output has a missing or malformed checkpoint") from None

        if pending is not None and properties.size == pending.end.output_bytes:
            payload = self.blob.download_blob(
                offset=progress.output_bytes, length=pending.end.output_bytes - progress.output_bytes,
                etag=properties.etag, match_condition=MatchConditions.IfNotModified,
                max_concurrency=1,
            ).readall()
            if sha256(payload).hexdigest() != pending.sha256:
                raise InspectionError("Pending output batch checksum mismatch; refusing to resume")
            progress = pending.end
        elif properties.size != progress.output_bytes:
            raise InspectionError("Output size disagrees with checkpoint; refusing to resume")
        if pending is not None:
            self._save(progress)
        self.blocks = properties.append_blob_committed_block_count or 0
        self.progress = progress
        self.complete = complete

    def heartbeat(self) -> None:
        if monotonic() - self.renewed_at >= 20:
            self.lease.renew()
            self.renewed_at = monotonic()

    def _valid_progress(self, progress: Progress) -> bool:
        return (
            all(type(value) is int and value >= 0 for value in asdict(progress).values())
            and progress.input_bytes <= self.identity["size"]
        )

    def _valid_batch(self, start: Progress, end: Progress) -> bool:
        return (
            self._valid_progress(end) and start.input_bytes < end.input_bytes
            and start.documents < end.documents
            and 0 < end.output_bytes - start.output_bytes <= MAX_BATCH_BYTES
        )

    def _save(
        self, progress: Progress, pending: PendingBatch | None = None, *, complete: bool = False,
    ) -> None:
        self.heartbeat()
        self.blob.set_blob_metadata(self._metadata(progress, pending, complete=complete), lease=self.lease)

    def append(self, payload: bytes, *, input_bytes: int, documents: int) -> None:
        if self.complete or self.blocks >= MAX_BLOCKS:
            raise InspectionError("Output is complete or reached Azure's append-block limit")
        start = self.progress
        end = Progress(input_bytes, start.output_bytes + len(payload), start.documents + documents)
        if not self._valid_batch(start, end):
            raise InspectionError("Invalid token batch size or input progress")
        self._save(start, PendingBatch(end, sha256(payload).hexdigest()))
        self.heartbeat()
        self.blob.append_block(
            payload, appendpos_condition=start.output_bytes, lease=self.lease, validate_content=True,
        )
        self._save(end)
        self.progress = end
        self.blocks += 1

    def mark_complete(self) -> None:
        if self.progress.input_bytes != self.identity["size"]:
            raise InspectionError("Input has not been completely read")
        self._save(self.progress, complete=True)
        self.complete = True
