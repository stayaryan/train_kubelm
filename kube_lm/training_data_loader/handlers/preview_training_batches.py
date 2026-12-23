"""Read a bounded batch preview; never train, deploy or publish anything."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from itertools import islice
from pathlib import Path

from azure.core.exceptions import AzureError

from data_engineering.sources import InspectionError

from ..entities.token_sources import AzureTokenSource, LocalTokenSource
from ..repositories.read_loader_config import DEFAULT_CONFIG_PATH, read_loader_config
from .create_training_data_loader import create_training_data_loader


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--blob", action="append", help="Repeat for each token blob")
    sources.add_argument("--local", action="append", type=Path, help="Local token JSONL fixture")
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sequence-mode", choices=("packed", "document"))
    parser.add_argument("--batches", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batches <= 0:
        parser.error("--batches must be positive")
    try:
        config = read_loader_config(args.config)
        overrides = {}
        if args.context_length is not None:
            overrides["context_length"] = args.context_length
        if args.batch_size is not None:
            overrides["batch_size"] = args.batch_size
        if args.sequence_mode is not None:
            overrides["sequence_mode"] = args.sequence_mode
        config = replace(config, **overrides)
        token_sources = (
            [AzureTokenSource(name, args.split) for name in args.blob]
            if args.blob else [LocalTokenSource(path, args.split) for path in args.local]
        )
        loader = create_training_data_loader(token_sources, split=args.split, config=config)
        for index, (inputs, targets) in enumerate(islice(loader, args.batches), start=1):
            valid_targets = int((targets != config.ignore_index).sum().item())
            print(
                f"Batch {index}: inputs={tuple(inputs.shape)}, "
                f"targets={tuple(targets.shape)}, dtype={inputs.dtype}, "
                f"device={inputs.device}, valid_targets={valid_targets}"
            )
    except AzureError as error:
        parser.exit(
            1, f"Azure read failed ({type(error).__name__}, "
            f"HTTP {getattr(error, 'status_code', None)}); verify identity and blob access.\n",
        )
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"Loader failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
