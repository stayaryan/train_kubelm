"""Read non-secret prepared-data settings."""

import json
from pathlib import Path

from ..entities.prepared_data_config import PreparedDataConfig


DEFAULT_PREPARED_CONFIG_PATH = Path(__file__).resolve().parents[1] / "prepared_data_config.json"


def read_prepared_data_config(path: Path = DEFAULT_PREPARED_CONFIG_PATH) -> PreparedDataConfig:
    with path.open(encoding="utf-8") as stream:
        values = json.load(stream)
    if not isinstance(values, dict):
        raise ValueError("Prepared-data configuration must be a JSON object")
    try:
        return PreparedDataConfig(**values)
    except TypeError:
        raise ValueError("Prepared-data configuration has missing or unknown settings") from None
