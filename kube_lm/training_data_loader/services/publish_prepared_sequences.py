"""Publish verified arrays first and their completion manifest last."""

from dataclasses import replace
from pathlib import Path

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_data_config import PreparedDataConfig
from ..entities.prepared_sequences import PreparedManifest, PreparedPublication
from ..repositories.prepared_artifact_store import PreparedArtifactPublisher
from ..repositories.read_and_write_prepared_manifest import (
    read_prepared_manifest, serialize_prepared_manifest,
)
from .validate_prepared_loader_config import validate_prepared_loader_config


def publish_prepared_sequences(
    store: PreparedArtifactPublisher, manifest_path: Path,
    config: LoaderConfig, prepared_config: PreparedDataConfig,
) -> PreparedManifest:
    manifest = read_prepared_manifest(manifest_path, prepared_config.manifest_max_bytes)
    if manifest.status != "complete" or manifest.publication is not None:
        raise ValueError("Only complete, not-yet-published prepared datasets may be published")
    validate_prepared_loader_config(manifest, config)
    expected_manifest = (
        f"{prepared_config.artifact_prefix}-sequences-{manifest.context_length}-manifest.json"
    )
    if manifest_path.name != expected_manifest:
        raise ValueError("Manifest filename does not match the configured artifact prefix/context")
    for split, item in manifest.splits.items():
        expected = f"{prepared_config.artifact_prefix}-{split}-sequences-{manifest.context_length}.npy"
        if item.file != expected:
            raise ValueError("Prepared filename does not match the configured artifact prefix/context")
    store.check_destinations([item.file for item in manifest.splits.values()] + [manifest_path.name])
    receipts = {
        item.file: store.upload_file(manifest_path.parent / item.file, item)
        for item in manifest.splits.values()
    }
    published = replace(
        manifest, publication=PreparedPublication(
            "complete", config.account_url, config.container, receipts,
        ),
    )
    payload = serialize_prepared_manifest(published)
    if len(payload) > prepared_config.manifest_max_bytes:
        raise ValueError("Publication manifest exceeds its size limit")
    store.upload_manifest(manifest_path.name, payload)
    return published
