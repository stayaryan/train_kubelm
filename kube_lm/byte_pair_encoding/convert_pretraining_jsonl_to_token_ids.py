"""Convert one pretraining JSONL input into a bounded local token-ID sample."""

import argparse
from collections.abc import Iterator, Sequence
from importlib.metadata import version
import json
from pathlib import Path

from data_engineering.sources import InspectionError, MIB

from .encode_text_with_tiktoken import encode_text_with_tiktoken
from .read_text_from_pretraining_jsonl import open_pretraining_jsonl_text
from .write_document_token_ids import write_document_token_ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", type=Path, help="Read a local JSONL file")
    source.add_argument("--blob", help="Read a processed JSONL blob in pretraining-data")
    parser.add_argument("--subscription", help="Explicitly scope existing Azure CLI access")
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--encoding", required=True, help="Name of an existing tiktoken encoding")
    parser.add_argument("--max-tokens", type=int, required=True, help="Maximum token IDs to write")
    parser.add_argument("--max-read-mib", type=int, default=64, help="Source read budget (default: 64)")
    parser.add_argument("--output-dir", type=Path, required=True, help="New local sample directory")
    args = parser.parse_args(argv)
    if args.max_tokens <= 0 or args.max_read_mib <= 0:
        parser.error("--max-tokens and --max-read-mib must be positive")
    if args.subscription is not None and args.blob is None:
        parser.error("--subscription requires --blob")

    tokens_written = 0
    documents_written = 0
    last_document_truncated = False

    def limit_tokens(encoded: Iterator[list[int]]) -> Iterator[list[int]]:
        nonlocal tokens_written, documents_written, last_document_truncated
        for ids in encoded:
            remaining = args.max_tokens - tokens_written
            last_document_truncated = len(ids) > remaining
            sample_ids = ids[:remaining] if last_document_truncated else ids
            tokens_written += len(sample_ids)
            documents_written += 1
            yield sample_ids
            if tokens_written == args.max_tokens:
                return
        if documents_written == 0:
            raise InspectionError("Input contains no documents")

    output = args.output_dir / "token-ids-sample.jsonl"
    try:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with open_pretraining_jsonl_text(
            local_path=args.local,
            blob_name=args.blob,
            expected_split=args.split,
            subscription=args.subscription,
            read_budget_bytes=args.max_read_mib * MIB,
        ) as documents:
            encoded = encode_text_with_tiktoken(documents, encoding_name=args.encoding)
            write_document_token_ids(limit_tokens(encoded), output)

        manifest = {
            "source": str(args.local) if args.local is not None else f"pretraining-data/{args.blob}",
            "split": args.split,
            "encoding": args.encoding,
            "tiktoken_version": version("tiktoken"),
            "max_read_mib": args.max_read_mib,
            "max_tokens": args.max_tokens,
            "tokens_written": tokens_written,
            "documents_written": documents_written,
            "last_document_truncated": last_document_truncated,
            "output": output.name,
        }
        manifest_path = args.output_dir / "manifest.json"
        temporary = args.output_dir / "manifest.tmp"
        with temporary.open("x", encoding="utf-8") as report:
            json.dump(manifest, report, indent=2)
            report.write("\n")
        temporary.rename(manifest_path)
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Wrote {tokens_written} token IDs to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
