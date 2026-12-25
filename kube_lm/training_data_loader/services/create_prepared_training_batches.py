"""Create shifted views and shuffled training batches from already prepared rows."""

import torch
from torch.utils.data import DataLoader, Dataset

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_data_config import PreparedDataConfig
from ..entities.token_sources import Split
from ..repositories.prepared_sequence_repository import PreparedSequenceRepository
from .create_training_batches import TokenSequence, collate_token_sequences


class PreparedNextTokenDataset(Dataset[TokenSequence]):
    def __init__(self, repository: PreparedSequenceRepository, config: LoaderConfig) -> None:
        if repository.context_length != config.context_length:
            raise ValueError("Prepared context length differs from the requested loader setting")
        self.repository = repository
        self.config = config

    def __len__(self) -> int:
        return self.repository.sequences

    def __getitem__(self, index: int) -> TokenSequence:
        row = torch.from_numpy(self.repository.read_sequence(index))
        inputs, targets = row[:-1], row[1:]
        if index == self.repository.sequences - 1:
            valid = self.repository.final_valid_targets
            if valid < self.config.context_length:
                # Clone before masking: input and target slices overlap in the row buffer.
                inputs, targets = inputs.clone(), targets.clone()
                inputs[valid:] = self.config.pad_token_id
                targets[valid:] = self.config.ignore_index
        return inputs, targets


def create_prepared_training_batches(
    repository: PreparedSequenceRepository, split: Split,
    config: LoaderConfig, prepared_config: PreparedDataConfig,
) -> DataLoader[TokenSequence]:
    if split not in ("train", "validation"):
        raise ValueError("Split must be train or validation")
    if (
        torch.distributed.is_available() and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        raise RuntimeError("Distributed prepared-data sampling is not implemented")
    dataset = PreparedNextTokenDataset(repository, config)
    shuffle = split == "train" and prepared_config.train_shuffle
    generator = torch.Generator().manual_seed(prepared_config.shuffle_seed) if shuffle else None
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=shuffle, generator=generator,
        num_workers=0, drop_last=False, pin_memory=config.pin_memory,
        collate_fn=collate_token_sequences,
    )
