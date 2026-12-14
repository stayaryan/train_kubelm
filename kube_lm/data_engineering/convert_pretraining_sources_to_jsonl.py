"""Convert all selected raw documents; publish to Azure only with --publish."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from create_pretraining_jsonl_samples import SOURCES
from deduplicate_and_write_pretraining_jsonl import PretrainingJsonlWriter
from inventory import positive
from publish_pretraining_jsonl_to_azure import MANIFEST_BLOB, open_azure_publisher
from sources import InspectionError, MIB, open_azure_source, open_local_source


SOURCE_ATTRIBUTION = {
    "fineweb": {
        "title": "FineWeb-Edu", "credit": "HuggingFaceFW",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "license": "ODC-By-1.0",
        "license_url": "https://opendatacommons.org/licenses/by/1-0/",
        "notice": "Dataset license does not replace rights in underlying web content.",
    },
    "kubernetes": {
        "title": "Kubernetes documentation", "credit": "The Kubernetes Authors",
        "url": "https://github.com/kubernetes/website",
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "notice": "English documentation converted from Markdown; supported examples retained.",
    },
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=(*SOURCES, "both"), default="both")
    parser.add_argument("--output-dir", type=Path, required=True, help="New run folder under results")
    parser.add_argument("--fineweb-local", type=Path, help="Local Parquet fixture instead of Azure")
    parser.add_argument("--kubernetes-local", type=Path, help="Local ZIP fixture instead of Azure")
    parser.add_argument("--subscription", help="Scope existing Azure CLI identity; never change default")
    parser.add_argument("--publish", action="store_true", help="Explicitly opt in to Azure writes")
    parser.add_argument("--max-read-mib", type=positive, default=8192, help="Fetched-byte budget per source")
    parser.add_argument("--max-document-mib", type=positive, default=2)
    parser.add_argument("--min-chars", type=positive, default=100)
    args = parser.parse_args(argv)
    if args.source == "fineweb" and args.kubernetes_local:
        parser.error("--kubernetes-local requires --source kubernetes or both")
    if args.source == "kubernetes" and args.fineweb_local:
        parser.error("--fineweb-local requires --source fineweb or both")
    return args


def save_status(directory, status, **details):
    temporary = directory / "run-status.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump({
            "status": status, "updated_at": datetime.now(timezone.utc).isoformat(), **details,
        }, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(directory / "run-status.json")


def save_manifest(directory, manifest):
    temporary = directory / "manifest.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(directory / "manifest.json")


def run(args):
    names = list(SOURCES) if args.source == "both" else [args.source]
    if args.output_dir.exists():
        raise InspectionError("Output directory already exists; choose a new path")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_status(args.output_dir, "in_progress", publish_requested=args.publish)
    counts = {}
    provenance = {}
    try:
        with ExitStack() as stack:
            publisher = None
            if args.publish:
                publisher = stack.enter_context(open_azure_publisher(args.subscription))
                publisher.check_destinations([
                    f"processed-{name}-{split}.jsonl"
                    for name in names for split in ("train", "validation")
                ] + [MANIFEST_BLOB])
            with PretrainingJsonlWriter(args.output_dir) as writer:
                counts = writer.counts
                for name in names:
                    blob, label, reader = SOURCES[name]
                    local = getattr(args, f"{name}_local")
                    opened = (
                        open_local_source(local, args.max_read_mib * MIB) if local else
                        open_azure_source("pretraining-data", blob, args.max_read_mib * MIB,
                                          args.subscription)
                    )
                    with opened as (source, metadata):
                        provenance[name] = {
                            **metadata, "size_bytes": source.size, "fetched_bytes": source.fetched,
                        }
                        save_status(args.output_dir, "in_progress", counts=counts,
                                    sources=provenance, current_source=name)
                        documents = reader(source, None, args.max_document_mib * MIB)
                        try:
                            writer.write_documents(documents, name, label, args.min_chars)
                        finally:
                            provenance[name]["fetched_bytes"] = source.fetched
                            documents.close()
                manifest = {
                    "mode": "full_preparation", "conversion_status": "complete",
                    "sources": provenance, "counts": counts, "outputs": writer.outputs,
                    "source_attribution": {name: SOURCE_ATTRIBUTION[name] for name in names},
                    "settings": {
                        "min_chars": args.min_chars, "max_read_mib": args.max_read_mib,
                        "max_document_mib": args.max_document_mib,
                    },
                    "deduplication": {
                        "method": "sha256 of normalized text; disk-backed SQLite",
                        "scope": names, "source_order": names, "first_document_wins": True,
                    },
                    "split_policy": "sha256(normalized text), first 16 hex digits modulo 100 == 0: validation",
                    "publication": {"status": "pending" if args.publish else "not_requested"},
                    "caveats": [
                        "All selected candidates scanned; exclusions are not usable training records.",
                        "See filtered-documents.jsonl for exact excluded paths and reasons.",
                        "Kubernetes conversion is not full Hugo rendering; unsupported constructs are filtered.",
                        "Exact deduplication only across selected sources in this run; no near-duplicate or benchmark check.",
                        "Minimum length, byte limits and 1% validation are provisional implementation defaults.",
                        "License/training/redistribution clearance must be reviewed before publication.",
                        "No tokenizer, cloud compute platform, or model training is implemented.",
                    ],
                }
            save_manifest(args.output_dir, manifest)
            if publisher:
                save_status(args.output_dir, "publishing", counts=counts, sources=provenance)
                manifest = publisher.publish(args.output_dir, manifest)
                save_manifest(args.output_dir, manifest)
            save_status(args.output_dir, "complete", publication=manifest["publication"],
                        counts=counts, sources=provenance)
            return manifest
    except Exception as error:
        # Persist failure rather than presenting partial files as a usable dataset.
        save_status(
            args.output_dir, "failed", error_type=type(error).__name__,
            counts=counts, sources=provenance,
            detail=str(error) if isinstance(error, InspectionError) else
            "Check source integrity, dependencies, access and limits; publication may be incomplete.",
            recovery="Do not consume this run or automatically retry uploads. Inspect Azure destinations first.",
        )
        raise


def main(argv=None):
    args = parse_args(argv)
    try:
        manifest = run(args)
    except Exception as error:
        detail = str(error) if isinstance(error, InspectionError) else type(error).__name__
        print(f"Full conversion failed: {detail}; inspect run-status.json", file=sys.stderr)
        return 1
    print(f"Report: {args.output_dir / 'manifest.json'}")
    print(f"Azure publication: {manifest['publication']['status']}")
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
