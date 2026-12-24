"""Settings for preparation, publication and random-access batching."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreparedDataConfig:
    artifact_prefix: str
    train_shuffle: bool
    shuffle_seed: int
    transfer_chunk_bytes: int
    manifest_max_bytes: int
    progress_every_sequences: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.artifact_prefix, str)
            or not self.artifact_prefix.startswith("processed-")
            or "/" in self.artifact_prefix or "\\" in self.artifact_prefix
        ):
            raise ValueError("artifact_prefix must be a root-level processed- filename prefix")
        if type(self.train_shuffle) is not bool:
            raise ValueError("train_shuffle must be a boolean")
        if type(self.shuffle_seed) is not int or not 0 <= self.shuffle_seed < 2**63:
            raise ValueError("shuffle_seed must be a nonnegative signed 64-bit integer")
        for name in ("transfer_chunk_bytes", "manifest_max_bytes", "progress_every_sequences"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
