"""Publish immutable prepared files; a manifest uploaded last marks completion."""

from contextlib import contextmanager
import hashlib
import json

from sources import InspectionError, MIB, open_azure_credential


MANIFEST_BLOB = "processed-pretraining-manifest.json"
ACCOUNT_URL = "https://kubelmstorage01.blob.core.windows.net"
CONTAINER = "pretraining-data"


def describe_azure_error(error):
    return (
        f"{type(error).__name__}, HTTP {getattr(error, 'status_code', None)}, "
        f"code {getattr(error, 'error_code', None)}"
    )


def validate_blob_name(name):
    if (not name.startswith("processed-") or "/" in name or "\\" in name
            or name in (".", "..")):
        raise InspectionError("Output blobs must be root-only processed- filenames")


class AzurePretrainingPublisher:
    def __init__(self, container):
        self.container = container

    def check_destinations(self, names):
        for name in names:
            validate_blob_name(name)
            with self.container.get_blob_client(name) as blob:
                if blob.exists():
                    raise InspectionError(
                        f"Destination {name} already exists; no overwrite or automatic deletion allowed"
                    )

    def upload_file(self, path, expected):
        from azure.storage.blob import ContentSettings

        validate_blob_name(path.name)
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(MIB), b""):
                checksum.update(chunk)
            if (path.stat().st_size != expected["size_bytes"]
                    or checksum.hexdigest() != expected["sha256"]):
                raise InspectionError(f"Staged output changed before publication: {path.name}")
            stream.seek(0)
            with self.container.get_blob_client(path.name) as blob:
                blob.upload_blob(
                    stream, length=expected["size_bytes"], overwrite=False,
                    max_concurrency=1, validate_content=True,
                    metadata={"sha256": expected["sha256"]},
                    content_settings=ContentSettings(content_type="application/x-ndjson"),
                )
                properties = blob.get_blob_properties()
                if (properties.size != expected["size_bytes"]
                        or properties.metadata.get("sha256") != expected["sha256"]):
                    raise InspectionError(f"Publication verification failed: {path.name}")
                return {"file": path.name, "etag": properties.etag}

    def publish(self, directory, manifest):
        from azure.core.exceptions import AzureError

        receipts = []
        for output in manifest["outputs"]:
            try:
                receipts.append(self.upload_file(directory / output["file"], output))
            except AzureError as error:
                raise InspectionError(
                    f"Publication failed or is unconfirmed for {output['file']} "
                    f"({describe_azure_error(error)}); inspect destinations before any retry"
                ) from error
        cloud_manifest = {
            **manifest,
            "publication": {
                "status": "complete", "account": "kubelmstorage01",
                "container": CONTAINER, "receipts": receipts,
            },
        }
        from azure.storage.blob import ContentSettings

        payload = json.dumps(cloud_manifest, ensure_ascii=True, allow_nan=False).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        try:
            with self.container.get_blob_client(MANIFEST_BLOB) as blob:
                blob.upload_blob(
                    payload, overwrite=False, validate_content=True,
                    metadata={"sha256": digest},
                    content_settings=ContentSettings(content_type="application/json"),
                )
                properties = blob.get_blob_properties()
                if properties.size != len(payload) or properties.metadata.get("sha256") != digest:
                    raise InspectionError("Cloud manifest verification failed; inspect before retrying")
        except AzureError as error:
            raise InspectionError(
                f"Publication completion is unconfirmed for {MANIFEST_BLOB} "
                f"({describe_azure_error(error)}); inspect destinations before any retry"
            ) from error
        return cloud_manifest


@contextmanager
def open_azure_publisher(subscription=None):
    from azure.storage.blob import ContainerClient

    with open_azure_credential(subscription) as credential:
        with ContainerClient(
            account_url=ACCOUNT_URL, container_name=CONTAINER, credential=credential,
            max_single_put_size=4 * MIB, max_block_size=4 * MIB, logging_enable=False,
        ) as container:
            yield AzurePretrainingPublisher(container)
