"""Compose document repositories without loading a tokenizer or training framework."""

from collections.abc import Sequence

from azure.core.credentials import TokenCredential

from ..entities.loader_config import LoaderConfig
from ..entities.token_sources import AzureTokenSource, LocalTokenSource
from ..repositories.azure_token_document_repository import AzureTokenDocumentRepository
from ..repositories.local_token_document_repository import LocalTokenDocumentRepository
from ..repositories.token_document_repository import TokenDocumentRepository


def create_token_repositories(
    sources: Sequence[AzureTokenSource | LocalTokenSource],
    config: LoaderConfig,
    *,
    credential: TokenCredential | None = None,
) -> list[TokenDocumentRepository]:
    if not sources:
        raise ValueError("At least one token source is required")
    repositories: list[TokenDocumentRepository] = []
    seen_sources: set[tuple[str, str]] = set()
    for source in sources:
        if isinstance(source, AzureTokenSource):
            identity = ("azure", source.blob_name)
            repository: TokenDocumentRepository = AzureTokenDocumentRepository(
                source, config, credential=credential,
            )
        elif isinstance(source, LocalTokenSource):
            identity = ("local", str(source.path.resolve()))
            repository = LocalTokenDocumentRepository(source, config)
        else:
            raise TypeError("Unsupported token source")
        if identity in seen_sources:
            raise ValueError("Duplicate token sources are not allowed")
        seen_sources.add(identity)
        repositories.append(repository)
    return repositories
