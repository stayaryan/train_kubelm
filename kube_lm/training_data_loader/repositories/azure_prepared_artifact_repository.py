"""Immutable Azure publication and ETag/checksum-verified local caching."""

from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from azure.core import MatchConditions
from azure.storage.blob import ContainerClient, ContentSettings

from data_engineering.sources import InspectionError

from ..entities.prepared_sequences import PreparedSplit
from .calculate_file_sha256 import calculate_file_sha256


def validate_prepared_blob_name(name: str) -> None:
    if not name.startswith("processed-") or "/" in name or "\\" in name:
        raise ValueError("Prepared blobs must have root-level processed- filenames")


class AzurePreparedArtifactRepository:
    def __init__(self, container: ContainerClient, chunk_bytes: int) -> None:
        self.container = container
        self.chunk_bytes = chunk_bytes

    def check_destinations(self, names: Sequence[str]) -> None:
        for name in names:
            validate_prepared_blob_name(name)
            with self.container.get_blob_client(name) as blob:
                if blob.exists():
                    raise InspectionError(
                        f"Destination already exists: {name}; inspect it, do not overwrite or delete to retry"
                    )

    def upload_file(self, path: Path, expected: PreparedSplit) -> str:
        validate_prepared_blob_name(expected.file)
        before = path.stat()
        if (
            before.st_size != expected.size_bytes
            or calculate_file_sha256(path, self.chunk_bytes) != expected.sha256
        ):
            raise InspectionError("Prepared file changed before publication")
        with path.open("rb") as stream, self.container.get_blob_client(expected.file) as blob:
            blob.upload_blob(
                stream, length=expected.size_bytes, overwrite=False, max_concurrency=1,
                validate_content=True, metadata={"sha256": expected.sha256},
                content_settings=ContentSettings(content_type="application/octet-stream"),
            )
            properties = blob.get_blob_properties()
            after = path.stat()
            if (
                properties.size != expected.size_bytes
                or properties.metadata.get("sha256") != expected.sha256
                or (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns)
            ):
                raise InspectionError("Prepared file publication verification failed")
            return properties.etag

    def upload_manifest(self, name: str, payload: bytes) -> None:
        validate_prepared_blob_name(name)
        digest = sha256(payload).hexdigest()
        with self.container.get_blob_client(name) as blob:
            blob.upload_blob(
                payload, overwrite=False, validate_content=True,
                metadata={"sha256": digest},
                content_settings=ContentSettings(content_type="application/json"),
            )
            properties = blob.get_blob_properties()
            if properties.size != len(payload) or properties.metadata.get("sha256") != digest:
                raise InspectionError("Prepared completion manifest publication is unconfirmed")

    def read_manifest(self, name: str, max_bytes: int) -> bytes:
        validate_prepared_blob_name(name)
        with self.container.get_blob_client(name) as blob:
            properties = blob.get_blob_properties()
            if properties.size > max_bytes:
                raise InspectionError("Azure prepared manifest exceeds its metadata read limit")
            payload = blob.download_blob(
                etag=properties.etag, match_condition=MatchConditions.IfNotModified,
                max_concurrency=1,
            ).readall()
            if (
                len(payload) != properties.size
                or sha256(payload).hexdigest() != properties.metadata.get("sha256")
            ):
                raise InspectionError("Azure prepared manifest checksum/length mismatch")
            return payload

    def download_file(self, directory: Path, expected: PreparedSplit, etag: str) -> None:
        validate_prepared_blob_name(expected.file)
        destination = directory / expected.file
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite cached data: {destination}")
        temporary = destination.with_name(destination.name + ".partial")
        with self.container.get_blob_client(expected.file) as blob:
            properties = blob.get_blob_properties()
            if (
                properties.etag != etag or properties.size != expected.size_bytes
                or properties.metadata.get("sha256") != expected.sha256
            ):
                raise InspectionError("Prepared blob differs from its publication receipt")
            downloader = blob.download_blob(
                etag=etag, match_condition=MatchConditions.IfNotModified, max_concurrency=1,
            )
            digest = sha256()
            total = 0
            with temporary.open("xb") as stream:
                for chunk in downloader.chunks():
                    stream.write(chunk)
                    total += len(chunk)
                    digest.update(chunk)
        if total != expected.size_bytes or digest.hexdigest() != expected.sha256:
            raise InspectionError("Cached prepared file checksum/length mismatch")
        temporary.rename(destination)
