"""Stream fixed-width uint32 rows into a new NumPy file without a corpus-sized array."""

from collections.abc import Iterable
import os
from pathlib import Path

import numpy as np

from ..entities.prepared_sequences import PREPARED_TOKEN_DTYPE


def write_prepared_sequence_array(
    path: Path,
    windows: Iterable[list[int]],
    *,
    sequences: int,
    context_length: int,
    pad_token_id: int,
) -> tuple[int, int]:
    if sequences <= 0 or context_length <= 0:
        raise ValueError("Prepared array dimensions must be positive")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite prepared data: {path}")
    partial = path.with_name(path.name + ".partial")
    dtype = np.dtype(PREPARED_TOKEN_DTYPE)
    rows = valid_targets = final_valid_targets = 0
    with partial.open("xb") as stream:
        np.lib.format.write_array_header_2_0(stream, {
            "descr": dtype.str, "fortran_order": False,
            "shape": (sequences, context_length + 1),
        })
        for window in windows:
            if rows >= sequences or not 2 <= len(window) <= context_length + 1:
                raise ValueError("Packed windows disagree with prepared array dimensions")
            if rows and final_valid_targets != context_length:
                raise ValueError("Only the final stored sequence may have a short tail")
            row = np.full(context_length + 1, pad_token_id, dtype=dtype)
            row[:len(window)] = window
            stream.write(row.tobytes())
            final_valid_targets = len(window) - 1
            valid_targets += final_valid_targets
            rows += 1
        if rows != sequences:
            raise ValueError("Prepared array ended before its declared sequence count")
        stream.flush()
        os.fsync(stream.fileno())
    partial.rename(path)
    return valid_targets, final_valid_targets
