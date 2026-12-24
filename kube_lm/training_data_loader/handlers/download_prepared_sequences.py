"""Cache prepared arrays once per machine/runtime with verified identities and checksums."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from azure.core.exceptions import AzureError
from azure.storage.blob import ContainerClient

from data_engineering.sources import InspectionError, open_azure_credential

from ..repositories.azure_prepared_artifact_repository import AzurePreparedArtifactRepository
from ..repositories.read_loader_config import DEFAULT_CONFIG_PATH, read_loader_config
from ..repositories.read_prepared_data_config import (
    DEFAULT_PREPARED_CONFIG_PATH, read_prepared_data_config,
)
from ..services.cache_prepared_sequences import cache_prepared_sequences


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--prepared-config", type=Path, default=DEFAULT_PREPARED_CONFIG_PATH)
    parser.add_argument("--manifest-blob", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = read_loader_config(args.config)
        prepared_config = read_prepared_data_config(args.prepared_config)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (
            open_azure_credential(config.subscription) as credential,
            ContainerClient(
                config.account_url, config.container, credential=credential,
                max_single_get_size=prepared_config.transfer_chunk_bytes,
                max_chunk_get_size=prepared_config.transfer_chunk_bytes, logging_enable=False,
            ) as container,
        ):
            store = AzurePreparedArtifactRepository(container, prepared_config.transfer_chunk_bytes)
            path = cache_prepared_sequences(
                store, args.manifest_blob, args.output_dir, config, prepared_config,
            )
        print(f"Verified cached prepared data: {path}", flush=True)
    except AzureError as error:
        parser.exit(1, f"Azure prepared-data download failed ({type(error).__name__}, "
                    f"HTTP {getattr(error, 'status_code', None)}).\n")
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"Prepared cache failed; no complete local cache was published: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
