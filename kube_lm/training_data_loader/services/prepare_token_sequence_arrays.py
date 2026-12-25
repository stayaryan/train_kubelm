"""Prepare reusable arrays from unchanged, previously profiled token sources."""

from collections.abc import Callable, Generator, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from data_engineering.sources import InspectionError

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_data_config import PreparedDataConfig
from ..entities.prepared_sequences import (
    PREPARED_FORMAT_VERSION, PREPARED_TOKEN_DTYPE, PreparedManifest, PreparedSplit,
)
from ..entities.token_source_snapshot import TokenSourceSnapshot
from ..entities.token_sources import TokenizerIdentity
from ..repositories.calculate_file_sha256 import calculate_file_sha256
from ..repositories.token_document_repository import TokenDocumentRepository
from ..repositories.write_prepared_sequence_array import write_prepared_sequence_array
from .create_next_token_sequences import create_token_windows


def _verified_documents(
    repositories: Sequence[TokenDocumentRepository], tokenizer: TokenizerIdentity,
    source_profiles: Sequence[dict],
) -> Generator[list[int], None, None]:
    if len(repositories) != len(source_profiles):
        raise ValueError("Source profile and repository counts disagree")
    for repository, expected in zip(repositories, source_profiles):
        documents = repository.read_documents(tokenizer)
        count = tokens_read = 0
        try:
            for tokens in documents:
                if count == 0:
                    snapshot = repository.snapshot
                    if snapshot is None or asdict(snapshot) != expected["source"]:
                        raise InspectionError("Token source differs from the verified profiling revision")
                count += 1
                tokens_read += len(tokens)
                yield tokens
        finally:
            documents.close()
        if count != expected["documents"] or tokens_read != expected["tokens"]:
            raise InspectionError("Token source counts disagree with the verified profile")


def prepare_token_sequence_arrays(
    repositories: Sequence[TokenDocumentRepository],
    tokenizer: TokenizerIdentity,
    config: LoaderConfig,
    prepared_config: PreparedDataConfig,
    profile: dict,
    output_directory: Path,
    *,
    sample_sequences: int | None = None,
    progress: Callable[[str, int], None] | None = None,
) -> PreparedManifest:
    if config.sequence_mode != "packed" or tokenizer.eos_token_id is None:
        raise ValueError("Prepared sequences require EOS-packed mode")
    if max(tokenizer.valid_token_ids) >= 2**32:
        raise ValueError("Tokenizer IDs do not fit the uint32 prepared format")
    if tokenizer.eos_token_id not in tokenizer.valid_token_ids or config.pad_token_id not in tokenizer.valid_token_ids:
        raise ValueError("Prepared EOS/padding IDs are not valid tokenizer IDs")
    if sample_sequences is not None and (type(sample_sequences) is not int or sample_sequences <= 0):
        raise ValueError("Sample sequence count must be positive")
    if (
        profile.get("status") != "complete" or profile.get("report_format_version") != 2
        or profile["loader_config"]["context_length"] != config.context_length
        or profile["loader_config"]["sequence_mode"] != "packed"
        or profile["loader_config"]["eos_token"] != config.eos_token
        or profile["tokenizer"] != {
            "encoding": tokenizer.encoding_name, "tiktoken_version": tokenizer.tiktoken_version,
            "eos_token_id": tokenizer.eos_token_id,
        }
    ):
        raise ValueError("Preparation requires a compatible complete packed-source profile")
    if len(repositories) != len(profile["sources"]):
        raise ValueError("Configured sources do not match the profile")
    for repository, source_profile in zip(repositories, profile["sources"]):
        if repository.split != source_profile["split"] or source_profile["status"] != "complete":
            raise ValueError("Source order or split differs from the completed profile")
    splits = {}
    suffix = "-sample" if sample_sequences is not None else ""
    for split in ("train", "validation"):
        selected = [repository for repository in repositories if repository.split == split]
        source_profiles = [source for source in profile["sources"] if source["split"] == split]
        counts = profile["splits"][split]
        rows = counts["windows"]
        if type(rows) is not int or rows <= 0:
            raise ValueError("Profile has invalid prepared sequence counts")
        if sample_sequences is not None:
            rows = min(rows, sample_sequences)
        name = f"{prepared_config.artifact_prefix}-{split}-sequences-{config.context_length}{suffix}.npy"
        path = output_directory / name
        documents = _verified_documents(selected, tokenizer, source_profiles)
        windows = create_token_windows(documents, config, eos_token_id=tokenizer.eos_token_id)

        def reported_windows() -> Generator[list[int], None, None]:
            limit = islice(windows, rows) if sample_sequences is not None else windows
            for index, window in enumerate(limit, start=1):
                if progress is not None and index % prepared_config.progress_every_sequences == 0:
                    progress(split, index)
                yield window

        reported = reported_windows()
        try:
            pairs, final_valid = write_prepared_sequence_array(
                path, reported, sequences=rows, context_length=config.context_length,
                pad_token_id=config.pad_token_id,
            )
        finally:
            reported.close()
            windows.close()
            documents.close()
        if sample_sequences is None and (
            pairs != counts["next_token_pairs"]
            or counts["stream_tokens"] != counts["tokens"] + counts["documents"]
        ):
            raise InspectionError("Prepared pairs disagree with the complete EOS-packed profile")
        splits[split] = PreparedSplit(
            split, name, rows, final_valid,
            None if sample_sequences is not None else counts["tokens"],
            None if sample_sequences is not None else counts["documents"],
            path.stat().st_size,
            calculate_file_sha256(path, prepared_config.transfer_chunk_bytes),
        )
    return PreparedManifest(
        PREPARED_FORMAT_VERSION, "sample" if sample_sequences is not None else "complete",
        datetime.now(timezone.utc).isoformat(), config.context_length, PREPARED_TOKEN_DTYPE,
        tokenizer.encoding_name, tokenizer.tiktoken_version, config.eos_token,
        tokenizer.eos_token_id, config.pad_token_id, max(tokenizer.valid_token_ids),
        tuple(TokenSourceSnapshot(**source["source"]) for source in profile["sources"]),
        splits,
    )
