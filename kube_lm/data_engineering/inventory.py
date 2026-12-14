"""Bounded, read-only inspection of local files or Azure blobs."""

import argparse
import json
from pathlib import Path
import sys
import zipfile

from archive_inspector import inspect_tar, inspect_zip
from parquet_inspector import inspect_parquet
from sources import InspectionError, MIB, open_azure_source, open_local_source


def inspect(source, name, args):
    magic = source.read(4)
    source.seek(0)
    if magic == b"PAR1":
        result = inspect_parquet(source, args)
    elif zipfile.is_zipfile(source):
        source.seek(0)
        result = inspect_zip(source, args)
    else:
        source.seek(0)
        if magic[:2] == b"\x1f\x8b":
            result = inspect_tar(source, args, compressed=True)
        elif name.lower().endswith(".tar"):
            result = inspect_tar(source, args, compressed=False)
        else:
            raise InspectionError("Unsupported format; expected Parquet, ZIP, TAR, or TAR.GZ")
    result.update({
        "source_bytes": source.size,
        "fetched_bytes": source.fetched,
        "caveats": [
            "Samples are not representative quality or usable-record-count estimates.",
            "License files are evidence to review, not confirmation of training permission.",
            "No extraction, cleaning, tokenization, or Azure writes performed.",
        ],
    })
    return result


def inspect_source(args):
    budget = args.max_read_mib * MIB
    if args.local:
        opened = open_local_source(args.local, budget)
        name = args.local.name
    else:
        opened = open_azure_source(args.container, args.blob, budget, args.subscription)
        name = args.blob
    with opened as (source, metadata):
        result = inspect(source, name, args)
        result.update(metadata)
    return result


def positive(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Must be greater than zero")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group(required=True)
    location.add_argument("--local", type=Path, help="Inspect a local file instead of Azure")
    location.add_argument("--blob", help="Single blob name; never discovers other containers")
    parser.add_argument("--container", default="pretraining-data")
    parser.add_argument("--subscription", help="Scope Azure reads without changing the CLI default")
    parser.add_argument("--samples", type=positive, default=3)
    parser.add_argument("--sample-bytes", type=positive, default=4096)
    parser.add_argument("--columns", nargs="+", help="Parquet columns to sample (default: text)")
    parser.add_argument("--max-read-mib", type=positive, default=64)
    parser.add_argument("--max-expanded-mib", type=positive, default=128)
    parser.add_argument("--max-member-mib", type=positive, default=16)
    parser.add_argument("--max-members", type=positive, default=100000)
    parser.add_argument("--report", type=Path, help="New local JSON file; refuses overwrite")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.report and args.report.exists():
            raise InspectionError("Report already exists; choose a new path")
        result = inspect_source(args)
        report = json.dumps(result, indent=2, ensure_ascii=True)
        if args.report:
            with args.report.open("x", encoding="utf-8") as output:
                output.write(report + "\n")
        else:
            print(report)
        return 0
    except Exception as error:
        # SDK errors can include request URLs; don't echo credentials or raw responses.
        if isinstance(error, InspectionError):
            detail = str(error)
        elif isinstance(error, ModuleNotFoundError):
            detail = f"Missing dependency {error.name!r}; install requirements.txt"
        else:
            detail = (
                f"{type(error).__name__}; check dependencies, access, limits, and source integrity"
            )
        print(f"Inspection failed: {detail}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
