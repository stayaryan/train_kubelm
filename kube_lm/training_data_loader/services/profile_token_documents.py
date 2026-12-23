"""Count raw tokens and selected-policy padding without retaining documents."""

from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import asdict
from time import perf_counter

from ..entities.document_length_profile import DocumentLengthProfile
from ..entities.loader_config import LoaderConfig
from ..entities.profiling_config import ProfilingConfig
from ..entities.token_sources import TokenizerIdentity
from ..repositories.token_document_repository import TokenDocumentRepository


def profile_token_documents(
    repository: TokenDocumentRepository,
    tokenizer: TokenizerIdentity,
    loader_config: LoaderConfig,
    profiling_config: ProfilingConfig,
    *,
    deadline: float,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    bounds = profiling_config.length_bucket_upper_bounds
    stats = DocumentLengthProfile(histogram_counts=[0] * (len(bounds) + 1))
    started = perf_counter()
    documents = repository.read_documents(tokenizer)
    try:
        for tokens in documents:
            if perf_counter() >= deadline:
                raise TimeoutError("Profiling deadline reached before the full source was read")
            length = len(tokens)
            pairs = max(length - 1, 0)
            full, tail = divmod(pairs, loader_config.context_length)
            stats.documents += 1
            stats.tokens += length
            stats.next_token_pairs += pairs
            stats.windows += full + bool(tail)
            stats.full_windows += full
            stats.partial_windows += bool(tail)
            stats.documents_without_pairs += not pairs
            stats.minimum_tokens = (
                length if stats.minimum_tokens is None else min(stats.minimum_tokens, length)
            )
            stats.maximum_tokens = max(stats.maximum_tokens, length)
            stats.histogram_counts[bisect_left(bounds, length)] += 1
            if progress is not None and stats.documents % profiling_config.progress_every_documents == 0:
                progress(stats.documents, stats.tokens)
    finally:
        documents.close()
    if perf_counter() >= deadline:
        raise TimeoutError("Profiling deadline reached before source completion was confirmed")
    snapshot = repository.snapshot
    if snapshot is None:
        raise ValueError("Repository did not provide source provenance")
    report = asdict(stats)
    report["source"] = asdict(snapshot)
    report["split"] = repository.split
    report["status"] = "complete"
    report["elapsed_seconds"] = perf_counter() - started
    report["length_bucket_upper_bounds"] = list(bounds)
    baseline = {
        key: report[key] for key in (
            "next_token_pairs", "windows", "full_windows", "partial_windows",
            "documents_without_pairs",
        )
    }
    baseline.update(padding_metrics(stats.windows, stats.next_token_pairs, loader_config.context_length))
    report["document_bounded_baseline"] = baseline
    report.update(sequence_layout(stats.tokens, stats.documents, baseline, loader_config))
    report["sequence_scope"] = "single_source"
    report["mean_document_tokens"] = stats.tokens / stats.documents if stats.documents else None
    return report


def padding_metrics(windows: int, pairs: int, context_length: int) -> dict:
    slots = windows * context_length
    padding = slots - pairs
    return {
        "token_slots": slots,
        "padding_slots": padding,
        "padding_fraction": padding / slots if slots else None,
    }


def sequence_layout(tokens: int, documents: int, baseline: dict, config: LoaderConfig) -> dict:
    layout = dict(baseline)
    eos_tokens = documents if config.sequence_mode == "packed" else 0
    stream_tokens = tokens + eos_tokens
    if config.sequence_mode == "packed":
        pairs = max(stream_tokens - 1, 0)
        full, tail = divmod(pairs, config.context_length)
        layout.update(
            next_token_pairs=pairs, windows=full + bool(tail),
            full_windows=full, partial_windows=int(bool(tail)), documents_without_pairs=0,
        )
        layout.update(padding_metrics(layout["windows"], pairs, config.context_length))
    layout.update(
        sequence_mode=config.sequence_mode,
        inserted_eos_tokens=eos_tokens,
        stream_tokens=stream_tokens,
        within_document_next_token_pairs=tokens - documents,
    )
    return layout


def summarize_split_profiles(profiles: Sequence[dict], config: LoaderConfig) -> dict:
    result = {}
    for split in ("train", "validation"):
        matching = [profile for profile in profiles if profile["split"] == split]
        if not matching:
            continue
        totals = {key: sum(profile[key] for profile in matching) for key in ("documents", "tokens")}
        baseline = {
            key: sum(profile["document_bounded_baseline"][key] for profile in matching)
            for key in (
                "next_token_pairs", "windows", "full_windows",
                "partial_windows", "documents_without_pairs",
            )
        }
        baseline.update(padding_metrics(baseline["windows"], baseline["next_token_pairs"], config.context_length))
        totals["document_bounded_baseline"] = baseline
        totals.update(sequence_layout(totals["tokens"], totals["documents"], baseline, config))
        totals["sequence_scope"] = "entire_split"
        totals["minimum_tokens"] = min(profile["minimum_tokens"] for profile in matching)
        totals["maximum_tokens"] = max(profile["maximum_tokens"] for profile in matching)
        totals["mean_document_tokens"] = totals["tokens"] / totals["documents"]
        totals["length_bucket_upper_bounds"] = matching[0]["length_bucket_upper_bounds"]
        totals["histogram_counts"] = [
            sum(profile["histogram_counts"][index] for profile in matching)
            for index in range(len(matching[0]["histogram_counts"]))
        ]
        result[split] = totals
    return result
