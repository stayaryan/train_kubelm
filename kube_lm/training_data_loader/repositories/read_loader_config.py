"""Read an explicit JSON configuration without silently accepting unknown keys."""

import json
from pathlib import Path

from ..entities.loader_config import LoaderConfig


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"


def read_loader_config(path: Path = DEFAULT_CONFIG_PATH) -> LoaderConfig:
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError("Loader configuration must be a JSON object")
    for key in ("train_blobs", "validation_blobs"):
        if not isinstance(values.get(key), list):
            raise ValueError(f"{key} must be a JSON array")
        values[key] = tuple(values[key])
    try:
        return LoaderConfig(**values)
    except TypeError:
        raise ValueError("Loader configuration has missing or unknown settings") from None
