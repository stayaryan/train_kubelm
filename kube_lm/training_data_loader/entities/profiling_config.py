"""Resource and histogram bounds for one profiling run."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProfilingConfig:
    length_bucket_upper_bounds: tuple[int, ...]
    benchmark_batches: int
    max_runtime_seconds: int
    progress_every_documents: int

    def __post_init__(self) -> None:
        bounds = self.length_bucket_upper_bounds
        if (
            not bounds or any(type(value) is not int or value <= 0 for value in bounds)
            or tuple(sorted(set(bounds))) != bounds
        ):
            raise ValueError("Length bucket bounds must be distinct increasing positive integers")
        for name in ("benchmark_batches", "max_runtime_seconds", "progress_every_documents"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
