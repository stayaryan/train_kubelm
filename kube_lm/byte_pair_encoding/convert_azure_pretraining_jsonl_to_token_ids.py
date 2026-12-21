"""Convert a published Azure JSONL blob into one resumable token-ID append blob."""

import argparse
from collections.abc import Iterator, Sequence
from importlib.metadata import version
from io import BufferedReader
from itertools import islice
import json
import sys

from azure.core import MatchConditions
from azure.core.exceptions import AzureError
from azure.storage.blob import ContainerClient
import tiktoken

from data_engineering.sources import InspectionError, MIB, open_azure_credential, open_azure_source

from .append_token_batches_to_azure import AppendTokenBatches, MAX_BATCH_BYTES
from .read_text_from_pretraining_jsonl import iter_pretraining_jsonl_text
from .write_document_token_ids import serialize_document_token_ids


ACCOUNT_URL = "https://kubelmstorage01.blob.core.windows.net"
CONTAINER = "pretraining-data"
INPUT_SPLITS = {
    f"processed-{source}-{split}.jsonl": split
    for source in ("fineweb", "kubernetes")
    for split in ("train", "validation")
}


def _verify_published_input(container: ContainerClient, name: str, etag: str, size: int) -> None:
    with container.get_blob_client("processed-pretraining-manifest.json") as blob:
        properties = blob.get_blob_properties()
        if properties.size > MIB:
            raise InspectionError("Pretraining manifest exceeds the read limit")
        try:
            manifest = json.loads(blob.download_blob(
                etag=properties.etag, match_condition=MatchConditions.IfNotModified,
                max_concurrency=1,
            ).readall())
            publication = manifest["publication"]
            if publication["status"] == "complete" and (
                any(item["file"] == name and item["etag"] == etag for item in publication["receipts"])
                and any(item["file"] == name and item["size_bytes"] == size for item in manifest["outputs"])
            ):
                return
        except (KeyError, TypeError, ValueError):
            raise InspectionError("Pretraining publication manifest is malformed") from None
    raise InspectionError("Input does not match a completed pretraining publication")


def _token_batches(
    records: Iterator[tuple[int, str]], encoding: tiktoken.Encoding, writer: AppendTokenBatches,
) -> Iterator[tuple[int, int, bytes]]:
    batch = bytearray()
    end = count = 0
    for next_offset, text in records:
        writer.heartbeat()
        row = serialize_document_token_ids(encoding.encode_ordinary(text))
        if len(row) > MAX_BATCH_BYTES:
            raise InspectionError("Encoded document exceeds the append batch limit")
        if len(batch) + len(row) > MAX_BATCH_BYTES:
            yield end, count, bytes(batch)
            batch.clear()
            count = 0
        batch.extend(row)
        count += 1
        end = next_offset
    if batch:
        yield end, count, bytes(batch)


def _azure_failure(error: AzureError) -> str:
    return f"{type(error).__name__}, HTTP {getattr(error, 'status_code', None)}"


def _convert(args: argparse.Namespace) -> None:
    encoding = tiktoken.get_encoding(args.encoding)
    split = INPUT_SPLITS[args.blob]
    with (
        open_azure_credential(args.subscription) as credential,
        ContainerClient(ACCOUNT_URL, CONTAINER, credential=credential, logging_enable=False) as container,
        open_azure_source(CONTAINER, args.blob, args.max_read_mib * MIB, args.subscription) as opened,
    ):
        source, metadata = opened
        _verify_published_input(container, args.blob, metadata["etag"], source.size)
        identity = {
            "input_blob": args.blob, "etag": metadata["etag"], "size": source.size, "split": split,
            "encoding": encoding.name, "tiktoken_version": version("tiktoken"),
        }
        with container.get_blob_client(args.output_blob) as blob, BufferedReader(source) as stream:
            writer = AppendTokenBatches(blob, identity)
            writer.ensure_blob()
            lease = blob.acquire_lease(lease_duration=60)
            try:
                writer.recover(lease)
                if not writer.complete:
                    stream.seek(writer.progress.input_bytes)
                    records = iter_pretraining_jsonl_text(
                        stream, metadata["source"], split, preceding_lines=writer.progress.documents,
                    )
                    batches = _token_batches(records, encoding, writer)
                    for end, count, payload in islice(batches, args.max_batches):
                        writer.append(payload, input_bytes=end, documents=count)
                    if writer.progress.input_bytes == source.size:
                        writer.mark_complete()
            finally:
                try:
                    lease.release()
                except AzureError as error:
                    print(f"Warning: Azure lease release failed ({_azure_failure(error)}); "
                          "the lease expires automatically.", file=sys.stderr)
        status = "complete" if writer.complete else "paused; rerun to resume"
        print(f"{args.output_blob}: {status}; {writer.progress.documents} documents committed")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blob", required=True, choices=INPUT_SPLITS)
    parser.add_argument("--output-blob", required=True, help="New or resumable processed-*-token-ids.jsonl blob")
    parser.add_argument("--encoding", required=True)
    parser.add_argument("--subscription", required=True)
    parser.add_argument("--max-read-mib", type=int, default=8192, help="Fetched source bytes budget (default: 8192)")
    parser.add_argument("--max-batches", type=int, help="Pause after this many new append blocks")
    parser.add_argument("--write-azure", action="store_true", required=True, help="Explicitly allow Azure writes")
    args = parser.parse_args(argv)
    if args.max_read_mib <= 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error("--max-read-mib and --max-batches must be positive")
    if (
        not args.output_blob.startswith("processed-")
        or not args.output_blob.endswith("-token-ids.jsonl")
        or "/" in args.output_blob or "\\" in args.output_blob
    ):
        parser.error("--output-blob must be a root-level processed-*-token-ids.jsonl name")
    try:
        _convert(args)
    except AzureError as error:
        parser.exit(1, f"Azure operation failed or was unconfirmed ({_azure_failure(error)}); "
                    "rerun with the same arguments to reconcile the checkpoint.\n")
    except (InspectionError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
