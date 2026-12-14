"""Read a few source documents and save local JSONL files; do not train a model."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from read_text_from_fineweb_parquet import iter_fineweb
from inventory import positive
from read_english_docs_from_kubernetes_zip import iter_kubernetes
from normalize_deduplicate_and_split_text import SampleStats, collect_sample
from sources import InspectionError, MIB, open_azure_source, open_local_source


SOURCES = {
    "fineweb": ("fineweb-edu-001.parquet", "fineweb-edu", iter_fineweb),
    "kubernetes": ("website-main.zip", "kubernetes-docs", iter_kubernetes),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New local directory")
    parser.add_argument("--local", type=Path, help="Use a local raw source instead of Azure")
    parser.add_argument("--subscription", help="Scope Azure reads without changing the CLI default")
    parser.add_argument("--limit", type=positive, default=5, help="Kept sample records (maximum 100)")
    parser.add_argument("--max-scan", type=positive, default=100, help="Candidate records (maximum 1000)")
    parser.add_argument("--max-read-mib", type=positive, default=64)
    parser.add_argument("--max-document-mib", type=positive, default=2)
    parser.add_argument("--min-chars", type=positive, default=100)
    args = parser.parse_args(argv)
    if args.limit > 100 or args.max_scan > 1000 or args.max_scan < args.limit:
        parser.error("Sample only: limit <= 100 and limit <= max-scan <= 1000")
    return args


def run(args):
    if args.output_dir.exists():
        raise InspectionError("Output directory already exists; choose a new path")
    blob, label, reader = SOURCES[args.source]
    opened = (
        open_local_source(args.local, args.max_read_mib * MIB) if args.local else
        open_azure_source("pretraining-data", blob, args.max_read_mib * MIB, args.subscription)
    )
    stats = SampleStats()
    with opened as (source, metadata):
        documents = reader(source, args.max_scan, args.max_document_mib * MIB)
        try:
            records = collect_sample(documents, label, args.limit, args.min_chars, stats)
        finally:
            documents.close()
        metadata = {**metadata, "size_bytes": source.size, "fetched_bytes": source.fetched}
    if not records:
        raise InspectionError(
            "No usable sample records. Filter counts: " + json.dumps(dict(stats.reasons))
        )
    manifest = {
        "mode": "sample_only",
        "source": metadata,
        "settings": {
            "limit": args.limit, "max_scan": args.max_scan, "min_chars": args.min_chars,
            "max_read_mib": args.max_read_mib,
            "max_document_mib": args.max_document_mib,
        },
        "counts": stats.as_dict(),
        "requested_sample_reached": len(records) == args.limit,
        "split_counts": {
            split: sum(record["split"] == split for record in records)
            for split in ("train", "validation")
        },
        "split_policy": "sha256(normalized text), first 16 hex digits modulo 100 == 0: validation",
        "caveats": [
            "Prefix sample, not a representative quality assessment or a full conversion.",
            "Exact deduplication within this sample only; no corpus-wide or benchmark overlap check.",
            "Split assignment is provisional; a small sample can contain no validation records.",
            "FineWeb dataset token_count is source metadata, not a count for transformed text.",
            "Licenses and redistribution requirements need review before publishing.",
            "Unsupported Markdown templates are filtered and listed in counts.issues.",
            "No Azure writes, full tokenization, or quality-score thresholds applied.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    destination = args.output_dir / f"processed-{args.source}-sample.jsonl"
    digest = hashlib.sha256()
    with destination.open("xb") as output:
        for record in records:
            line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
            output.write(line)
            digest.update(line)
    manifest["output"] = {"file": destination.name, "sha256": digest.hexdigest()}
    # A manifest is written last; a directory without it is not a completed run.
    with (args.output_dir / "manifest.json").open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=True, allow_nan=False)
        output.write("\n")
    return destination, manifest


def main(argv=None):
    args = parse_args(argv)
    try:
        destination, manifest = run(args)
        print(f"Sample: {destination}")
        print(json.dumps(manifest["counts"], indent=2))
        if not manifest["requested_sample_reached"]:
            print("Warning: source/scan limit reached before the requested kept count", file=sys.stderr)
        return 0
    except Exception as error:
        if isinstance(error, InspectionError):
            detail = str(error)
        elif isinstance(error, ModuleNotFoundError):
            detail = f"Missing dependency {error.name!r}; install requirements.txt"
        else:
            detail = f"{type(error).__name__}; check dependencies, access, source integrity, and limits"
        print(f"Sample conversion failed: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
