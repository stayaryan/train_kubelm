"""Validate a cached NumPy artifact once, then read independent rows by index."""

from pathlib import Path

import numpy as np

from ..entities.prepared_sequences import PreparedManifest, PreparedSplit
from .calculate_file_sha256 import calculate_file_sha256


class MappedPreparedSequenceRepository:
    def __init__(
        self, directory: Path, manifest: PreparedManifest, split: PreparedSplit,
        *, checksum_chunk_bytes: int,
    ) -> None:
        self.context_length = manifest.context_length
        self.sequences = split.sequences
        self.final_valid_targets = split.final_valid_targets
        self._array: np.memmap | None = None
        path = directory / split.file
        if (
            path.stat().st_size != split.size_bytes
            or calculate_file_sha256(path, checksum_chunk_bytes) != split.sha256
        ):
            raise ValueError("Prepared array size or checksum mismatch")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if not isinstance(array, np.memmap):
            if isinstance(array, np.lib.npyio.NpzFile):
                array.close()
            raise ValueError("Expected a memory-mappable NumPy array")
        if (
            array.dtype.str != manifest.token_dtype
            or array.shape != (split.sequences, manifest.context_length + 1)
            or not array.flags.c_contiguous
            or array.offset + array.nbytes != split.size_bytes
        ):
            del array
            raise ValueError("Prepared array header disagrees with its manifest")
        self._array = array

    def read_sequence(self, index: int) -> np.ndarray:
        if self._array is None:
            raise RuntimeError("Prepared array repository is closed")
        if type(index) is not int or not 0 <= index < self.sequences:
            raise IndexError("Prepared sequence index is out of range")
        # Return owned int64 storage: target views must not mutate the read-only mapping.
        return np.array(self._array[index], dtype=np.int64, copy=True)

    def close(self) -> None:
        self._array = None
