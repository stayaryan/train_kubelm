"""Construct document-bounded next-token pairs with right-padded tails."""

from collections.abc import Iterable, Iterator
import warnings

from ..entities.loader_config import LoaderConfig


def create_next_token_sequences(
    documents: Iterable[list[int]], config: LoaderConfig,
) -> Iterator[tuple[list[int], list[int]]]:
    for document_number, tokens in enumerate(documents, start=1):
        if len(tokens) < 2:
            warnings.warn(
                f"Document {document_number} has fewer than two tokens; no next-token "
                "pair can be formed from it.",
                RuntimeWarning, stacklevel=2,
            )
            continue
        for start in range(0, len(tokens) - 1, config.context_length):
            pair_count = min(config.context_length, len(tokens) - start - 1)
            padding_count = config.context_length - pair_count
            inputs = tokens[start:start + pair_count] + [config.pad_token_id] * padding_count
            targets = (
                tokens[start + 1:start + pair_count + 1]
                + [config.ignore_index] * padding_count
            )
            yield inputs, targets
