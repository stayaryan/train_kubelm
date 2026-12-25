"""Random-access storage contract for prepared token rows."""

from typing import Protocol

import numpy as np


class PreparedSequenceRepository(Protocol):
    context_length: int
    sequences: int
    final_valid_targets: int

    def read_sequence(self, index: int) -> np.ndarray:
        ...
