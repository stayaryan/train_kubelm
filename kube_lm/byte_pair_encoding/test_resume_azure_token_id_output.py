from contextlib import contextmanager, nullcontext, redirect_stdout
from io import StringIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from azure.core import MatchConditions
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import BlobType

from byte_pair_encoding import convert_azure_pretraining_jsonl_to_token_ids as converter
from byte_pair_encoding.append_token_batches_to_azure import (
    AppendTokenBatches, CHECKPOINT_KEY, Progress,
)
from data_engineering.sources import InspectionError, RangeReader


class AppendBlob:
    def __init__(self):
        self.data = bytearray()
        self.metadata = None
        self.blocks = 0
        self.lease = Mock()
        self.crash = None

    def get_blob_properties(self, **kwargs):
        if self.metadata is None:
            raise ResourceNotFoundError("not created")
        return SimpleNamespace(
            size=len(self.data), metadata=self.metadata, etag=f'"{self.blocks}"',
            blob_type=BlobType.APPENDBLOB, append_blob_committed_block_count=self.blocks,
        )

    def create_append_blob(self, *, metadata, match_condition, **kwargs):
        assert match_condition is MatchConditions.IfMissing and self.metadata is None
        self.metadata = metadata

    def acquire_lease(self, *, lease_duration):
        assert lease_duration == 60
        return self.lease

    def set_blob_metadata(self, metadata, *, lease):
        assert lease is self.lease
        self.metadata = metadata

    def append_block(self, payload, *, appendpos_condition, lease, validate_content):
        assert lease is self.lease and validate_content
        assert appendpos_condition == len(self.data)
        if self.crash == "before":
            raise TimeoutError("append did not reach Azure")
        self.data.extend(payload)
        self.blocks += 1
        if self.crash == "after":
            raise TimeoutError("Azure saved the append; response was lost")

    def download_blob(self, *, offset, length, etag, match_condition, **kwargs):
        assert match_condition is MatchConditions.IfNotModified
        assert etag == f'"{self.blocks}"'
        return SimpleNamespace(readall=lambda: self.data[offset:offset + length])


class AzureResumeTests(unittest.TestCase):
    def test_restart_retries_only_a_batch_that_did_not_land(self):
        payload = b"[1,2]\n"
        for crash in ("before", "after"):
            with self.subTest(crash=crash):
                blob = AppendBlob()
                writer = AppendTokenBatches(blob, {"size": 30})
                writer.ensure_blob()
                writer.recover(blob.lease)
                blob.crash = crash
                with self.assertRaises(TimeoutError):
                    writer.append(payload, input_bytes=30, documents=1)

                blob.crash = None
                resumed = AppendTokenBatches(blob, {"size": 30})
                resumed.ensure_blob()
                resumed.recover(blob.lease)
                if crash == "before":
                    self.assertEqual(resumed.progress, Progress())
                    resumed.append(payload, input_bytes=30, documents=1)
                else:
                    self.assertEqual(resumed.progress, Progress(30, len(payload), 1))
                resumed.mark_complete()
                self.assertEqual(blob.data, payload)
                self.assertEqual(blob.blocks, 1)
                self.assertTrue(json.loads(blob.metadata[CHECKPOINT_KEY])["complete"])

    def test_restart_refuses_an_unexpected_batch_or_source_revision(self):
        blob = AppendBlob()
        writer = AppendTokenBatches(blob, {"size": 30, "etag": "first"})
        writer.ensure_blob()
        writer.recover(blob.lease)
        blob.crash = "after"
        with self.assertRaises(TimeoutError):
            writer.append(b"[1]\n", input_bytes=30, documents=1)
        blob.data[1] = ord("2")
        with self.assertRaisesRegex(InspectionError, "checksum mismatch"):
            writer.recover(blob.lease)
        with self.assertRaisesRegex(InspectionError, "different input or tokenizer"):
            AppendTokenBatches(blob, {"size": 30, "etag": "changed"}).recover(blob.lease)
        self.assertEqual(blob.data, b"[2]\n")

    def test_converter_resumes_at_next_record_and_noops_when_complete(self):
        texts = ["\u00e9", "b", "c"]
        source_name = "processed-fineweb-train.jsonl"
        source_etag = '"published"'
        lines = [
            (json.dumps({"text": text, "split": "train"}, ensure_ascii=False) + "\n").encode()
            for text in texts
        ]
        payload = b"".join(lines)
        blob = AppendBlob()
        manifest_payload = json.dumps({
            "publication": {
                "status": "complete", "receipts": [{"file": source_name, "etag": source_etag}],
            },
            "outputs": [{"file": source_name, "size_bytes": len(payload)}],
        }).encode()
        manifest = Mock()
        manifest.get_blob_properties.return_value = SimpleNamespace(
            size=len(manifest_payload), etag='"manifest"',
        )
        manifest.download_blob.return_value.readall.return_value = manifest_payload
        container = Mock()
        container.get_blob_client.side_effect = lambda name: nullcontext(
            manifest if name == "processed-pretraining-manifest.json" else blob
        )

        @contextmanager
        def open_source(*args):
            with RangeReader(
                len(payload), lambda start, size: payload[start:start + size], len(payload),
                block_size=7,
            ) as stream:
                yield stream, {"etag": source_etag, "source": source_name}

        encoding = SimpleNamespace(name="test", encode_ordinary=lambda text: [ord(text)])
        args = [
            "--blob", source_name, "--output-blob", "processed-fineweb-train-token-ids.jsonl",
            "--encoding", "test", "--subscription", "test", "--write-azure",
        ]
        with (
            patch.object(converter, "open_azure_credential", return_value=nullcontext(object())),
            patch.object(converter, "ContainerClient", return_value=nullcontext(container)),
            patch.object(converter, "open_azure_source", side_effect=open_source),
            patch.object(converter.tiktoken, "get_encoding", return_value=encoding),
            patch.object(converter, "MAX_BATCH_BYTES", 10),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(converter.main(args + ["--max-batches", "1"]), 0)
            state = json.loads(blob.metadata[CHECKPOINT_KEY])
            self.assertEqual(state["progress"]["input_bytes"], len(lines[0]))
            self.assertFalse(state["complete"])
            self.assertEqual(converter.main(args), 0)
            self.assertEqual(converter.main(args), 0)

        self.assertEqual(blob.data, b"[233]\n[98]\n[99]\n")
        self.assertEqual(blob.blocks, 2)
        self.assertTrue(json.loads(blob.metadata[CHECKPOINT_KEY])["complete"])
