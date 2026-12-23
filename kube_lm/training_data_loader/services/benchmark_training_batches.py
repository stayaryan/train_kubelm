"""Measure a bounded CPU loader prefix, separately from the full-corpus profile."""

from collections.abc import Sequence
from time import perf_counter

from ..entities.loader_config import LoaderConfig
from ..entities.profiling_config import ProfilingConfig
from ..entities.token_sources import Split, TokenizerIdentity
from ..repositories.token_document_repository import TokenDocumentRepository
from .create_training_batches import create_training_batches


def benchmark_training_batches(
    repositories: Sequence[TokenDocumentRepository],
    split: Split,
    tokenizer: TokenizerIdentity,
    loader_config: LoaderConfig,
    profiling_config: ProfilingConfig,
    *,
    deadline: float,
) -> dict:
    started = perf_counter()
    loader = create_training_batches(repositories, split, tokenizer, loader_config)
    iterator = iter(loader)
    batches = sequences = slots = valid_pairs = 0
    first_batch_seconds = None
    try:
        while batches < profiling_config.benchmark_batches:
            if perf_counter() >= deadline:
                raise TimeoutError("Benchmark deadline reached")
            try:
                inputs, targets = next(iterator)
            except StopIteration:
                break
            batches += 1
            sequences += inputs.shape[0]
            slots += targets.numel()
            valid_pairs += int((targets != loader_config.ignore_index).sum().item())
            if first_batch_seconds is None:
                first_batch_seconds = perf_counter() - started
            if perf_counter() >= deadline:
                raise TimeoutError("Benchmark deadline reached")
    finally:
        del iterator
    elapsed = perf_counter() - started
    return {
        "split": split, "device": "cpu", "scope": "bounded_source_prefix",
        "requested_batches": profiling_config.benchmark_batches,
        "measured_batches": batches, "sequences": sequences,
        "token_slots": slots, "valid_next_token_pairs": valid_pairs,
        "first_batch_seconds": first_batch_seconds, "elapsed_seconds": elapsed,
        "sequences_per_second": sequences / elapsed,
        "valid_pairs_per_second": valid_pairs / elapsed,
        "token_slots_per_second": slots / elapsed,
        "padding_fraction": (slots - valid_pairs) / slots if slots else None,
        "reached_requested_batches": batches == profiling_config.benchmark_batches,
    }
