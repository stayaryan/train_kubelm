from dataclasses import replace
from io import BufferedReader, BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_engineering.sources import InspectionError

from training_data_loader.entities.token_sources import LocalTokenSource, TokenizerIdentity
from training_data_loader.repositories.local_token_document_repository import (
    LocalTokenDocumentRepository,
)
from training_data_loader.repositories.read_jsonl_token_documents import read_jsonl_token_documents
from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.services.load_tokenizer_identity import load_tokenizer_identity


class TokenDocumentReadingTests(unittest.TestCase):
    def setUp(self):
        self.config = read_loader_config()
        self.tokenizer = TokenizerIdentity("fixture", "fixture-version", frozenset({0, 1, 2, 4, 9}))

    def read(self, payload, **kwargs):
        with BufferedReader(BytesIO(payload)) as stream:
            return list(read_jsonl_token_documents(
                stream, "fixture", self.tokenizer, max_line_bytes=64, **kwargs,
            ))

    def test_local_repository_preserves_rows_and_reads_again_for_another_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.jsonl"
            path.write_bytes(b"[1,2]\n[4,9]\n")
            repository = LocalTokenDocumentRepository(
                LocalTokenSource(path, "train"), self.config,
            )
            for _ in range(2):
                self.assertEqual(
                    list(repository.read_documents(self.tokenizer)), [[1, 2], [4, 9]],
                )

    def test_malformed_records_and_invalid_ids_fail_without_echoing_content(self):
        for payload in (
            b"", b"\n", b"[]\n", b'{"text":"private-fixture-content"}\n',
            b"[true,1]\n", b"[1.0,2]\n", b"[-1,2]\n", b"[3,4]\n",
            b"[999999,2]\n", b"[1,\n", b"\xff\n",
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(InspectionError) as caught:
                    self.read(payload)
                self.assertNotIn("private-fixture-content", str(caught.exception))

    def test_limits_and_checkpoint_counts_are_enforced(self):
        with self.assertRaisesRegex(InspectionError, "line limit"):
            self.read(b"[" + b"1," * 40 + b"2]\n")
        for count in (0, 2):
            with self.subTest(count=count), self.assertRaisesRegex(InspectionError, "count"):
                self.read(b"[1,2]\n", expected_documents=count)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.jsonl"
            path.write_bytes(b"[1,2]\n")
            repository = LocalTokenDocumentRepository(
                LocalTokenSource(path, "train"), replace(self.config, max_read_bytes=2),
            )
            with self.assertRaisesRegex(InspectionError, "budget"):
                list(repository.read_documents(self.tokenizer))

    def test_vocabulary_gaps_are_not_accepted_as_token_ids(self):
        class FixtureEncoding:
            name = "fixture"
            special_tokens_set = {"<end>"}

            def token_byte_values(self):
                return [b"a", b"b"]

            def encode_single_token(self, token):
                return {b"a": 0, b"b": 2, "<end>": 9}[token]

        with (
            patch(
                "training_data_loader.services.load_tokenizer_identity.tiktoken.get_encoding",
                return_value=FixtureEncoding(),
            ),
            patch(
                "training_data_loader.services.load_tokenizer_identity.version",
                return_value="fixture-version",
            ),
        ):
            identity = load_tokenizer_identity("fixture", "<end>")
            self.assertEqual(identity.eos_token_id, 9)
            with self.assertRaisesRegex(ValueError, "existing special token"):
                load_tokenizer_identity("fixture", "<missing>")
        self.assertEqual(identity.valid_token_ids, frozenset({0, 2, 9}))

    def test_configuration_rejects_bad_types_and_unknown_settings(self):
        for overrides in (
            {"context_length": 0}, {"batch_size": True}, {"max_read_bytes": -1},
            {"ignore_index": 0}, {"pin_memory": "false"},
            {"account_url": "https://example.test?credential=forbidden"},
            {"train_blobs": self.config.validation_blobs},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(self.config, **overrides)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            original = Path(__file__).parents[1] / "config.json"
            values = json.loads(original.read_text(encoding="utf-8"))
            values["unknown_setting"] = "not-allowed"
            path.write_text(json.dumps(values), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                read_loader_config(path)


if __name__ == "__main__":
    unittest.main()
