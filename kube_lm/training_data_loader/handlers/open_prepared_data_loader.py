"""Open cached prepared data without JSON parsing, vocabulary downloads or packing."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from torch.utils.data import DataLoader

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_data_config import PreparedDataConfig
from ..entities.token_sources import Split
from ..repositories.mapped_prepared_sequence_repository import MappedPreparedSequenceRepository
from ..repositories.read_and_write_prepared_manifest import read_prepared_manifest
from ..services.create_prepared_training_batches import create_prepared_training_batches
from ..services.create_training_batches import TokenSequence
from ..services.validate_prepared_loader_config import validate_prepared_loader_config


@contextmanager
def open_prepared_data_loader(
    manifest_path: Path, *, split: Split, config: LoaderConfig,
    prepared_config: PreparedDataConfig, allow_sample: bool = False,
) -> Iterator[DataLoader[TokenSequence]]:
    manifest = read_prepared_manifest(manifest_path, prepared_config.manifest_max_bytes)
    if manifest.status != "complete" and not allow_sample:
        raise ValueError("A sample manifest is not a full training dataset")
    if split not in ("train", "validation"):
        raise ValueError("Split must be train or validation")
    validate_prepared_loader_config(manifest, config)
    repository = MappedPreparedSequenceRepository(
        manifest_path.parent, manifest, manifest.splits[split],
        checksum_chunk_bytes=prepared_config.transfer_chunk_bytes,
    )
    try:
        yield create_prepared_training_batches(repository, split, config, prepared_config)
    finally:
        repository.close()
