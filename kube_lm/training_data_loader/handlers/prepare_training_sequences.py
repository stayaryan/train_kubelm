"""Create a sample or complete prepared train/validation arrays; never upload implicitly."""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from azure.core.exceptions import AzureError

from data_engineering.sources import InspectionError, open_azure_credential

from ..entities.token_sources import AzureTokenSource
from ..repositories.read_and_write_prepared_manifest import write_prepared_manifest
from ..repositories.read_loader_config import DEFAULT_CONFIG_PATH, read_loader_config
from ..repositories.read_prepared_data_config import (
    DEFAULT_PREPARED_CONFIG_PATH, read_prepared_data_config,
)
from ..services.load_tokenizer_identity import load_tokenizer_identity
from ..services.prepare_token_sequence_arrays import prepare_token_sequence_arrays
from .create_token_repositories import create_token_repositories


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--prepared-config", type=Path, default=DEFAULT_PREPARED_CONFIG_PATH)
    parser.add_argument("--profile-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-sequences", type=int)
    args = parser.parse_args(argv)
    if args.sample_sequences is not None and args.sample_sequences <= 0:
        parser.error("--sample-sequences must be positive")
    try:
        config = read_loader_config(args.config)
        prepared_config = read_prepared_data_config(args.prepared_config)
        with args.profile_report.open("rb") as stream:
            payload = stream.read(prepared_config.manifest_max_bytes + 1)
        if len(payload) > prepared_config.manifest_max_bytes:
            raise ValueError("Source profile exceeds its metadata read limit")
        profile = json.loads(payload)
        if not isinstance(profile, dict):
            raise ValueError("Source profile must be a JSON object")
        tokenizer = load_tokenizer_identity(config.encoding_name, config.eos_token)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with open_azure_credential(config.subscription) as credential:
            sources = (
                [AzureTokenSource(name, "train") for name in config.train_blobs]
                + [AzureTokenSource(name, "validation") for name in config.validation_blobs]
            )
            repositories = create_token_repositories(sources, config, credential=credential)
            manifest = prepare_token_sequence_arrays(
                repositories, tokenizer, config, prepared_config, profile, args.output_dir,
                sample_sequences=args.sample_sequences,
                progress=lambda split, count: print(f"{split}: {count} sequences", flush=True),
            )
        suffix = "-sample" if args.sample_sequences is not None else ""
        manifest_path = args.output_dir / (
            f"{prepared_config.artifact_prefix}-sequences-{config.context_length}{suffix}-manifest.json"
        )
        write_prepared_manifest(manifest_path, manifest)
        for split, item in manifest.splits.items():
            print(
                f"{split}: {item.sequences} rows of {config.context_length + 1} IDs; "
                f"final valid targets={item.final_valid_targets}; bytes={item.size_bytes}",
                flush=True,
            )
        print(f"{manifest.status}: {manifest_path}", flush=True)
    except AzureError as error:
        parser.exit(1, f"Azure preparation read failed ({type(error).__name__}, "
                    f"HTTP {getattr(error, 'status_code', None)}); no data was uploaded.\n")
    except (InspectionError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Preparation failed; no completion manifest was published: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
