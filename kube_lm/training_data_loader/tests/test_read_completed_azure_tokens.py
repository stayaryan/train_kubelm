from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace
from time import perf_counter
import unittest
from unittest.mock import MagicMock, patch

from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError
from azure.storage.blob import BlobType

from data_engineering.sources import InspectionError

from training_data_loader.entities.token_sources import AzureTokenSource, TokenizerIdentity
from training_data_loader.repositories.azure_token_document_repository import (
    AzureTokenDocumentRepository,
)
from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.repositories.read_profiling_config import read_profiling_config
from training_data_loader.services.benchmark_training_batches import benchmark_training_batches


MODULE = "training_data_loader.repositories.azure_token_document_repository"


class CompletedAzureTokenReadingTests(unittest.TestCase):
    def setUp(self):
        self.config = read_loader_config()
        self.source = AzureTokenSource(self.config.train_blobs[0], "train")
        self.tokenizer = TokenizerIdentity("fixture", "fixture-version", frozenset(range(10)))
        self.payload = b"[1,2,3]\n[4,5]\n"
        self.checkpoint = {
            "version": 1, "complete": True, "pending": None,
            "identity": {
                "input_blob": self.source.blob_name.removesuffix("-token-ids.jsonl") + ".jsonl",
                "etag": "input-etag", "size": 123, "split": "train",
                "encoding": "fixture", "tiktoken_version": "fixture-version",
            },
            "progress": {
                "input_bytes": 123, "output_bytes": len(self.payload), "documents": 2,
            },
        }

    def client(self, checkpoint=None):
        client = MagicMock()
        client.__enter__.return_value = client
        client.get_blob_properties.return_value = SimpleNamespace(
            metadata={"tokenization_checkpoint": json.dumps(
                self.checkpoint if checkpoint is None else checkpoint,
            )},
            size=len(self.payload), etag="output-etag", blob_type=BlobType.APPENDBLOB,
        )
        client.download_blob.side_effect = lambda **kwargs: SimpleNamespace(
            readall=lambda: self.payload[kwargs["offset"]:kwargs["offset"] + kwargs["length"]],
        )
        return client

    def test_completed_blob_uses_pinned_bounded_ranges_and_external_credential(self):
        client = self.client()
        credential = MagicMock()
        with patch(f"{MODULE}.BlobClient", return_value=client) as factory:
            repository = AzureTokenDocumentRepository(
                self.source, self.config, credential=credential,
            )
            self.assertEqual(list(repository.read_documents(self.tokenizer)), [[1, 2, 3], [4, 5]])
        factory.assert_called_once_with(
            account_url=self.config.account_url, container_name=self.config.container,
            blob_name=self.source.blob_name, credential=credential, logging_enable=False,
        )
        for call in client.download_blob.call_args_list:
            self.assertEqual(call.kwargs["etag"], "output-etag")
            self.assertEqual(call.kwargs["match_condition"], MatchConditions.IfNotModified)
            self.assertLessEqual(call.kwargs["length"], len(self.payload))
        credential.close.assert_not_called()
        client.__exit__.assert_called_once()

    def test_bad_checkpoint_is_rejected_before_fetching_payload(self):
        mutations = [
            lambda state: state.update(complete=False),
            lambda state: state.update(pending={"unfinished": True}),
            lambda state: state.update(version=True),
            lambda state: state["identity"].update(encoding="other"),
            lambda state: state["identity"].update(tiktoken_version="other"),
            lambda state: state["identity"].update(split="validation"),
            lambda state: state["identity"].update(input_blob="other.jsonl"),
            lambda state: state["progress"].update(input_bytes=122),
            lambda state: state["progress"].update(output_bytes=len(self.payload) - 1),
            lambda state: state["progress"].update(documents=True),
        ]
        for mutate in mutations:
            state = deepcopy(self.checkpoint)
            mutate(state)
            client = self.client(state)
            with self.subTest(checkpoint=state), patch(f"{MODULE}.BlobClient", return_value=client):
                repository = AzureTokenDocumentRepository(
                    self.source, self.config, credential=MagicMock(),
                )
                with self.assertRaisesRegex(InspectionError, "checkpoint"):
                    list(repository.read_documents(self.tokenizer))
                client.download_blob.assert_not_called()
                client.__exit__.assert_called_once()

    def test_count_mismatch_and_changed_or_truncated_blob_fail(self):
        state = deepcopy(self.checkpoint)
        state["progress"]["documents"] = 3
        client = self.client(state)
        with patch(f"{MODULE}.BlobClient", return_value=client):
            repository = AzureTokenDocumentRepository(self.source, self.config, credential=MagicMock())
            with self.assertRaisesRegex(InspectionError, "count"):
                list(repository.read_documents(self.tokenizer))
        for error in (ResourceModifiedError("changed fixture revision"), None):
            client = self.client()
            client.download_blob.side_effect = error
            client.download_blob.return_value.readall.return_value = b"[1"
            with self.subTest(error=error), patch(f"{MODULE}.BlobClient", return_value=client):
                repository = AzureTokenDocumentRepository(
                    self.source, self.config, credential=MagicMock(),
                )
                with self.assertRaises((InspectionError, ResourceModifiedError)):
                    list(repository.read_documents(self.tokenizer))

    def test_cli_auth_is_explicitly_scoped_and_wrong_split_never_reads(self):
        client = self.client()
        with (
            patch(f"{MODULE}.BlobClient", return_value=client),
            patch(f"{MODULE}.open_azure_credential", return_value=nullcontext(MagicMock())) as auth,
        ):
            repository = AzureTokenDocumentRepository(self.source, self.config)
            list(repository.read_documents(self.tokenizer))
            auth.assert_called_once_with(self.config.subscription)
        with self.assertRaisesRegex(ValueError, "configured split"):
            AzureTokenDocumentRepository(
                AzureTokenSource(self.config.validation_blobs[0], "train"), self.config,
            )

    def test_read_budget_is_enforced_before_blob_download(self):
        client = self.client()
        with patch(f"{MODULE}.BlobClient", return_value=client):
            repository = AzureTokenDocumentRepository(
                self.source, replace(self.config, max_read_bytes=1), credential=MagicMock(),
            )
            with self.assertRaisesRegex(InspectionError, "budget"):
                list(repository.read_documents(self.tokenizer))
        client.download_blob.assert_not_called()

    def test_revision_change_between_profile_and_benchmark_is_rejected(self):
        client = self.client()
        with patch(f"{MODULE}.BlobClient", return_value=client):
            repository = AzureTokenDocumentRepository(self.source, self.config, credential=MagicMock())
            list(repository.read_documents(self.tokenizer))
            self.assertEqual(repository.snapshot.revision, "output-etag")
            client.get_blob_properties.return_value.etag = "different-output-etag"
            client.download_blob.reset_mock()
            with self.assertRaisesRegex(InspectionError, "changed between reads"):
                list(repository.read_documents(self.tokenizer))
            client.download_blob.assert_not_called()

    def test_packed_prefix_benchmark_closes_azure_reader_before_source_eof(self):
        client = self.client()
        config = replace(self.config, context_length=3, batch_size=1)
        identity = replace(self.tokenizer, eos_token_id=9)
        profiling = replace(read_profiling_config(), benchmark_batches=1)
        with patch(f"{MODULE}.BlobClient", return_value=client):
            repository = AzureTokenDocumentRepository(self.source, config, credential=MagicMock())
            result = benchmark_training_batches(
                [repository], "train", identity, config, profiling,
                deadline=perf_counter() + 30,
            )
        self.assertEqual(result["valid_next_token_pairs"], 3)
        client.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
