"""Read profiling settings separately from normal loader configuration."""

import json
from pathlib import Path

from ..entities.profiling_config import ProfilingConfig


DEFAULT_PROFILING_CONFIG_PATH = Path(__file__).resolve().parents[1] / "profiling_config.json"


def read_profiling_config(path: Path = DEFAULT_PROFILING_CONFIG_PATH) -> ProfilingConfig:
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict) or not isinstance(values.get("length_bucket_upper_bounds"), list):
        raise ValueError("Profiling configuration requires a length_bucket_upper_bounds array")
    values["length_bucket_upper_bounds"] = tuple(values["length_bucket_upper_bounds"])
    try:
        return ProfilingConfig(**values)
    except TypeError:
        raise ValueError("Profiling configuration has missing or unknown settings") from None
