"""Compose repositories and services for the training program."""

from collections.abc import Sequence

from azure.core.credentials import TokenCredential
from torch.utils.data import DataLoader

from ..entities.loader_config import LoaderConfig
from ..entities.token_sources import AzureTokenSource, LocalTokenSource, Split
from ..services.create_training_batches import TokenSequence, create_training_batches
from ..services.load_tokenizer_identity import load_tokenizer_identity
from .create_token_repositories import create_token_repositories


def create_training_data_loader(
    sources: Sequence[AzureTokenSource | LocalTokenSource],
    *,
    split: Split,
    config: LoaderConfig,
    credential: TokenCredential | None = None,
) -> DataLoader[TokenSequence]:
    if not sources:
        raise ValueError("At least one token source is required")
    if split not in ("train", "validation"):
        raise ValueError("Split must be train or validation")
    if any(source.split != split for source in sources):
        raise ValueError("Train and validation sources cannot be mixed")
    repositories = create_token_repositories(sources, config, credential=credential)
    tokenizer = load_tokenizer_identity(
        config.encoding_name, config.eos_token if config.sequence_mode == "packed" else None,
    )
    return create_training_batches(repositories, split, tokenizer, config)
