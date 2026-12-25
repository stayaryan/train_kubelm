"""Download one complete immutable dataset before opening a memory-mapped loader."""

from pathlib import Path

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_data_config import PreparedDataConfig
from ..repositories.prepared_artifact_store import PreparedArtifactDownloader
from ..repositories.read_and_write_prepared_manifest import (
    parse_prepared_manifest, write_prepared_manifest,
)
from .validate_prepared_loader_config import validate_prepared_loader_config


def cache_prepared_sequences(
    store: PreparedArtifactDownloader, manifest_name: str, directory: Path,
    config: LoaderConfig, prepared_config: PreparedDataConfig,
) -> Path:
    if (
        not manifest_name.startswith("processed-") or "/" in manifest_name
        or "\\" in manifest_name or not manifest_name.endswith("-manifest.json")
    ):
        raise ValueError("Expected a root-level processed prepared-manifest name")
    manifest = parse_prepared_manifest(store.read_manifest(
        manifest_name, prepared_config.manifest_max_bytes,
    ))
    publication = manifest.publication
    if (
        manifest.status != "complete" or publication is None
        or publication.account_url != config.account_url or publication.container != config.container
    ):
        raise ValueError("Prepared manifest is not a completed publication in the requested storage")
    validate_prepared_loader_config(manifest, config)
    for item in manifest.splits.values():
        store.download_file(directory, item, publication.receipts[item.file])
    path = directory / manifest_name
    write_prepared_manifest(path, manifest)
    return path
