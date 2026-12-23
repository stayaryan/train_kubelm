"""Prepare CPU tensors from repository interfaces, without Azure dependencies."""

from collections.abc import Generator, Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..entities.loader_config import LoaderConfig
from ..entities.token_sources import Split, TokenizerIdentity
from ..repositories.token_document_repository import TokenDocumentRepository
from .create_next_token_sequences import create_next_token_sequences


TokenSequence = tuple[Tensor, Tensor]


class NextTokenDataset(IterableDataset[TokenSequence]):
    def __init__(
        self, repositories: Sequence[TokenDocumentRepository], split: Split,
        tokenizer: TokenizerIdentity, config: LoaderConfig,
    ) -> None:
        super().__init__()
        if split not in ("train", "validation"):
            raise ValueError("Split must be train or validation")
        if not repositories:
            raise ValueError("At least one token document repository is required")
        if any(repository.split != split for repository in repositories):
            raise ValueError("Train and validation sources cannot be mixed")
        if config.pad_token_id not in tokenizer.valid_token_ids:
            raise ValueError("Configured pad_token_id is not a valid tokenizer ID")
        if config.sequence_mode == "packed" and (
            tokenizer.eos_token_id is None or type(tokenizer.eos_token_id) is not int
            or tokenizer.eos_token_id not in tokenizer.valid_token_ids
        ):
            raise ValueError("Packed sequences require a valid existing EOS token ID")
        self.repositories = tuple(repositories)
        self.tokenizer = tokenizer
        self.config = config

    def __iter__(self) -> Iterator[TokenSequence]:
        if get_worker_info() is not None:
            raise RuntimeError("Use num_workers=0; multiworker source sharding is not implemented")
        if (
            torch.distributed.is_available() and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise RuntimeError("Distributed source sharding is not implemented")
        produced = False
        documents = self._read_documents()
        try:
            for inputs, targets in create_next_token_sequences(
                documents, self.config, eos_token_id=self.tokenizer.eos_token_id,
            ):
                produced = True
                yield (
                    torch.tensor(inputs, dtype=torch.int64),
                    torch.tensor(targets, dtype=torch.int64),
                )
        finally:
            documents.close()
        if not produced:
            raise ValueError("The token sources did not contain any next-token training pairs")

    def _read_documents(self) -> Generator[list[int], None, None]:
        for repository in self.repositories:
            documents = repository.read_documents(self.tokenizer)
            try:
                yield from documents
            finally:
                documents.close()


def collate_token_sequences(samples: list[TokenSequence]) -> tuple[Tensor, Tensor]:
    inputs, targets = zip(*samples)
    return torch.stack(inputs), torch.stack(targets)


def create_training_batches(
    repositories: Sequence[TokenDocumentRepository], split: Split,
    tokenizer: TokenizerIdentity, config: LoaderConfig,
) -> DataLoader[TokenSequence]:
    dataset = NextTokenDataset(repositories, split, tokenizer, config)
    return DataLoader(
        dataset, batch_size=config.batch_size, num_workers=0,
        drop_last=False, pin_memory=config.pin_memory, collate_fn=collate_token_sequences,
    )
