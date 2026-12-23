"""Profile complete token sources and benchmark a bounded loader prefix."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
from time import perf_counter

from azure.core.exceptions import AzureError
from azure.identity import ManagedIdentityCredential
import torch

from data_engineering.sources import InspectionError, open_azure_credential

from ..entities.token_sources import AzureTokenSource
from ..repositories.read_loader_config import DEFAULT_CONFIG_PATH, read_loader_config
from ..repositories.read_profiling_config import DEFAULT_PROFILING_CONFIG_PATH, read_profiling_config
from ..repositories.write_profiling_report import write_profiling_report
from ..services.benchmark_training_batches import benchmark_training_batches
from ..services.load_tokenizer_identity import load_tokenizer_identity
from ..services.profile_token_documents import profile_token_documents, summarize_split_profiles
from .create_token_repositories import create_token_repositories


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--profiling-config", type=Path, default=DEFAULT_PROFILING_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--auth", choices=("azure-cli", "managed-identity"), required=True)
    args = parser.parse_args(argv)
    started = perf_counter()
    try:
        config = read_loader_config(args.config)
        profiling_config = read_profiling_config(args.profiling_config)
        deadline = started + profiling_config.max_runtime_seconds
        args.output_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cannot initialize profiling run: {error}\n")
    report = {
        "report_format_version": 2,
        "status": "in_progress", "started_at": datetime.now(timezone.utc).isoformat(),
        "loader_config": asdict(config), "profiling_config": asdict(profiling_config),
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
        },
        "sources": [], "benchmarks": [],
    }
    try:
        tokenizer = load_tokenizer_identity(
            config.encoding_name, config.eos_token if config.sequence_mode == "packed" else None,
        )
        report["tokenizer"] = {
            "encoding": tokenizer.encoding_name, "tiktoken_version": tokenizer.tiktoken_version,
            "eos_token_id": tokenizer.eos_token_id,
        }
        credentials = (
            ManagedIdentityCredential() if args.auth == "managed-identity"
            else open_azure_credential(config.subscription)
        )
        with credentials as credential:
            sources = (
                [AzureTokenSource(name, "train") for name in config.train_blobs]
                + [AzureTokenSource(name, "validation") for name in config.validation_blobs]
            )
            repositories = create_token_repositories(sources, config, credential=credential)
            for index, repository in enumerate(repositories, start=1):
                print(f"Profiling source {index}/{len(repositories)} ({repository.split})", flush=True)
                profile = profile_token_documents(
                    repository, tokenizer, config, profiling_config, deadline=deadline,
                    progress=lambda documents, tokens: print(
                        f"  {documents} documents; {tokens} tokens", flush=True,
                    ),
                )
                report["sources"].append(profile)
                write_profiling_report(args.output_dir, f"source-{index}.json", profile)
            report["splits"] = summarize_split_profiles(report["sources"], config)
            for split in ("train", "validation"):
                selected = [repository for repository in repositories if repository.split == split]
                benchmark = benchmark_training_batches(
                    selected, split, tokenizer, config, profiling_config, deadline=deadline,
                )
                report["benchmarks"].append(benchmark)
        report["status"] = "complete"
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["elapsed_seconds"] = perf_counter() - started
        write_profiling_report(args.output_dir, "report.json", report)
        print(f"Complete report: {args.output_dir / 'report.json'}", flush=True)
    except (AzureError, InspectionError, OSError, ValueError, TimeoutError) as error:
        report["status"] = "failed"
        report["error"] = (
            f"{type(error).__name__}, HTTP {getattr(error, 'status_code', None)}"
            if isinstance(error, AzureError) else str(error)
        )
        report["elapsed_seconds"] = perf_counter() - started
        write_profiling_report(args.output_dir, "failure.json", report)
        parser.exit(1, f"Profiling failed: {report['error']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
