"""Explicitly publish new prepared sequence artifacts; never overwrite existing blobs."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from azure.core.exceptions import AzureError
from azure.storage.blob import ContainerClient

from data_engineering.sources import InspectionError, open_azure_credential

from ..repositories.azure_prepared_artifact_repository import AzurePreparedArtifactRepository
from ..repositories.read_and_write_prepared_manifest import write_prepared_manifest
from ..repositories.read_loader_config import DEFAULT_CONFIG_PATH, read_loader_config
from ..repositories.read_prepared_data_config import (
    DEFAULT_PREPARED_CONFIG_PATH, read_prepared_data_config,
)
from ..services.publish_prepared_sequences import publish_prepared_sequences


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--prepared-config", type=Path, default=DEFAULT_PREPARED_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--write-azure", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        config = read_loader_config(args.config)
        prepared_config = read_prepared_data_config(args.prepared_config)
        with (
            open_azure_credential(config.subscription) as credential,
            ContainerClient(
                config.account_url, config.container, credential=credential,
                max_single_put_size=prepared_config.transfer_chunk_bytes,
                max_block_size=prepared_config.transfer_chunk_bytes, logging_enable=False,
            ) as container,
        ):
            store = AzurePreparedArtifactRepository(container, prepared_config.transfer_chunk_bytes)
            manifest = publish_prepared_sequences(store, args.manifest, config, prepared_config)
        write_prepared_manifest(args.manifest.parent / "publication.json", manifest)
        print(f"Published complete prepared dataset: {args.manifest.name}", flush=True)
    except AzureError as error:
        parser.exit(
            1, f"Azure publication failed or is unconfirmed ({type(error).__name__}, "
            f"HTTP {getattr(error, 'status_code', None)}); inspect blobs before retrying.\n",
        )
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"Prepared publication failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
