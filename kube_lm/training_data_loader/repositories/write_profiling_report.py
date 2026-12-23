"""Persist reports atomically; never overwrite another run."""

import json
from pathlib import Path


def write_profiling_report(output_directory: Path, name: str, report: dict) -> None:
    destination = output_directory / name
    temporary = output_directory / (name + ".tmp")
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite report: {destination}")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.rename(destination)
