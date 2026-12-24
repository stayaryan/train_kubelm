"""Shared compatibility gate before publication, cache transfer or training reads."""

from importlib.metadata import version

from ..entities.loader_config import LoaderConfig
from ..entities.prepared_sequences import PreparedManifest


def validate_prepared_loader_config(manifest: PreparedManifest, config: LoaderConfig) -> None:
    if (
        config.sequence_mode != "packed" or manifest.context_length != config.context_length
        or manifest.encoding_name != config.encoding_name or manifest.eos_token != config.eos_token
        or manifest.pad_token_id != config.pad_token_id
        or manifest.tiktoken_version != version("tiktoken")
    ):
        raise ValueError("Prepared data is incompatible with the current tokenizer/loader configuration")
