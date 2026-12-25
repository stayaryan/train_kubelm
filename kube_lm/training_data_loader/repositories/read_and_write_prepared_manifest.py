"""Bound and validate prepared metadata; publish local manifests atomically."""

from dataclasses import asdict
import json
from pathlib import Path

from ..entities.prepared_sequences import PreparedManifest, PreparedPublication, PreparedSplit
from ..entities.token_source_snapshot import TokenSourceSnapshot


def parse_prepared_manifest(payload: bytes) -> PreparedManifest:
    try:
        values = json.loads(payload)
        if not isinstance(values, dict):
            raise ValueError("Expected an object")
        values["sources"] = tuple(TokenSourceSnapshot(**item) for item in values["sources"])
        values["splits"] = {
            name: PreparedSplit(**item) for name, item in values["splits"].items()
        }
        publication = values.get("publication")
        if publication is not None:
            values["publication"] = PreparedPublication(**publication)
        return PreparedManifest(**values)
    except (KeyError, TypeError, AttributeError):
        raise ValueError("Prepared manifest is malformed or has missing/unknown fields") from None


def read_prepared_manifest(path: Path, max_bytes: int) -> PreparedManifest:
    with path.open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("Prepared manifest exceeds its read limit")
    return parse_prepared_manifest(payload)


def serialize_prepared_manifest(manifest: PreparedManifest) -> bytes:
    return (json.dumps(asdict(manifest), indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_prepared_manifest(path: Path, manifest: PreparedManifest) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite prepared manifest: {path}")
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("xb") as stream:
        stream.write(serialize_prepared_manifest(manifest))
    temporary.rename(path)
