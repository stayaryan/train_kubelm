"""Create fixed-size next-token pairs from packed or document-bounded streams."""

from collections.abc import Generator, Iterable
import warnings

from ..entities.loader_config import LoaderConfig


def create_next_token_sequences(
    documents: Iterable[list[int]], config: LoaderConfig,
    *, eos_token_id: int | None = None,
) -> Generator[tuple[list[int], list[int]], None, None]:
    windows = create_token_windows(documents, config, eos_token_id=eos_token_id)
    try:
        for window in windows:
            yield _create_pair(window, config)
    finally:
        windows.close()


def create_token_windows(
    documents: Iterable[list[int]], config: LoaderConfig,
    *, eos_token_id: int | None = None,
) -> Generator[list[int], None, None]:
    if config.sequence_mode == "packed":
        if eos_token_id is None or type(eos_token_id) is not int or eos_token_id < 0:
            raise ValueError("Packed sequences require a resolved EOS token ID")
        yield from _pack_documents(documents, config, eos_token_id)
        return
    for document_number, tokens in enumerate(documents, start=1):
        if len(tokens) < 2:
            warnings.warn(
                f"Document {document_number} has fewer than two tokens; no next-token "
                "pair can be formed from it.",
                RuntimeWarning, stacklevel=2,
            )
            continue
        for start in range(0, len(tokens) - 1, config.context_length):
            yield tokens[start:start + config.context_length + 1]


def _pack_documents(
    documents: Iterable[list[int]], config: LoaderConfig, eos_token_id: int,
) -> Generator[list[int], None, None]:
    buffer: list[int] = []
    for tokens in documents:
        if not tokens:
            raise ValueError("Cannot pack an empty token document")
        for segment in (tokens, (eos_token_id,)):
            offset = 0
            while offset < len(segment):
                length = min(config.context_length + 1 - len(buffer), len(segment) - offset)
                buffer.extend(segment[offset:offset + length])
                offset += length
                if len(buffer) == config.context_length + 1:
                    yield buffer
                    # The last target becomes the next input; do not drop a transition.
                    buffer = buffer[-1:]
    if len(buffer) >= 2:
        yield buffer


def _create_pair(tokens: list[int], config: LoaderConfig) -> tuple[list[int], list[int]]:
    padding = config.context_length - len(tokens) + 1
    return (
        tokens[:-1] + [config.pad_token_id] * padding,
        tokens[1:] + [config.ignore_index] * padding,
    )
