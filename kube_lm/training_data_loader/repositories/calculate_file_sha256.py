"""Compute file-integrity hashes with bounded memory."""

from hashlib import sha256
from pathlib import Path


def calculate_file_sha256(path: Path, chunk_bytes: int) -> str:
    if chunk_bytes <= 0:
        raise ValueError("Hash chunk size must be positive")
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()
