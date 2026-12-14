from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from azure.core.exceptions import AzureError, HttpResponseError, ResourceExistsError
import pyarrow as pa
import pyarrow.parquet as pq

import convert_pretraining_sources_to_jsonl as conversion
from normalize_deduplicate_and_split_text import Document
from publish_pretraining_jsonl_to_azure import (
    AzurePretrainingPublisher, MANIFEST_BLOB, open_azure_publisher, validate_blob_name,
)
from sources import InspectionError, MIB, RangeReader


class MemoryContainer:
    def __init__(self):
        self.files = {}
        self.uploads = []
        self.fail_on = None
        self.corrupt_size = None
        self.race_on = None

    @contextmanager
    def get_blob_client(self, name):
        container = self

        class Blob:
            def exists(self):
                return name in container.files

            def upload_blob(self, data, **kwargs):
                if name == container.fail_on:
                    raise AzureError("Injected transport failure")
                if name == container.race_on:
                    container.files[name] = (b"concurrent writer", {})
                if name in container.files:
                    if not kwargs["overwrite"]:
                        raise ResourceExistsError("Already exists")
                payload = data.read() if hasattr(data, "read") else data
                container.files[name] = (payload, kwargs.get("metadata", {}))
                container.uploads.append((name, kwargs))

            def get_blob_properties(self):
                payload, metadata = container.files[name]
                return SimpleNamespace(
                    size=len(payload) + (1 if name == container.corrupt_size else 0),
                    metadata=metadata, etag='"stored-etag"',
                )

        yield Blob()


class FullPretrainingConversionTests(unittest.TestCase):
    def fixtures(self, root):
        fineweb = root / "raw.parquet"
        texts = [f"Document {number}: meaningful English training content." for number in range(1100)]
        pq.write_table(pa.table({
            "text": texts + [" " + texts[0] + "\r\n", None, "x", "invalid\x00document"],
            "id": [str(number) for number in range(1104)],
        }), fineweb, row_group_size=64)
        kubernetes = root / "raw.zip"
        with zipfile.ZipFile(kubernetes, "w") as archive:
            archive.writestr("site/content/en/docs/a.md", texts[0])
            archive.writestr("site/content/en/docs/b.md", "A configuration example.\n```yaml\nkind: Pod\n```")
            archive.writestr("site/content/en/docs/c.md", "{{< unknown >}}")
            archive.writestr("site/content/en/docs/_index.md", "---\ntitle: Docs\n---\n")
            archive.writestr("site/content/fr/docs/d.md", "Excluded French file")
        return fineweb, kubernetes

    def arguments(self, root, fineweb, kubernetes, *flags):
        return conversion.parse_args([
            "--output-dir", str(root / "run"), "--fineweb-local", str(fineweb),
            "--kubernetes-local", str(kubernetes), "--min-chars", "10", *flags,
        ])

    def test_full_run_cross_source_deduplication_splits_and_exclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fineweb, kubernetes = self.fixtures(root)
            originals = [path.read_bytes() for path in (fineweb, kubernetes)]
            args = self.arguments(root, fineweb, kubernetes)
            with patch.object(conversion, "open_azure_publisher") as azure:
                manifest = conversion.run(args)
            azure.assert_not_called()
            self.assertEqual(manifest["counts"]["fineweb"]["read"], 1104)
            self.assertEqual(manifest["counts"]["fineweb"]["kept"], 1100)
            self.assertEqual(manifest["counts"]["fineweb"]["duplicate"], 1)
            self.assertEqual(manifest["counts"]["fineweb"]["filtered"], 3)
            self.assertEqual(manifest["counts"]["kubernetes"]["duplicate"], 1)
            self.assertEqual(manifest["counts"]["kubernetes"]["kept"], 1)
            issues = [json.loads(line) for line in
                      (args.output_dir / "filtered-documents.jsonl").read_bytes().splitlines()]
            self.assertTrue(any(issue["reason"] == "unsupported_shortcode:unknown"
                                and issue["document"].endswith("c.md") for issue in issues))
            records = []
            for output in manifest["outputs"]:
                payload = (args.output_dir / output["file"]).read_bytes()
                self.assertEqual(hashlib.sha256(payload).hexdigest(), output["sha256"])
                records.extend(json.loads(line) for line in payload.splitlines())
            self.assertEqual(len(records), 1101)
            self.assertEqual(len({record["text"] for record in records}), 1101)
            for record in records:
                digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
                self.assertEqual(record["split"],
                                 "validation" if int(digest[:16], 16) % 100 == 0 else "train")
            self.assertIn("```yaml\nkind: Pod\n```", records[-1]["text"])
            for counts in manifest["counts"].values():
                self.assertEqual(counts["read"],
                                 counts["kept"] + counts["filtered"] + counts["duplicate"])
            self.assertEqual(manifest["publication"]["status"], "not_requested")
            self.assertEqual(json.loads((args.output_dir / "run-status.json").read_text())["status"],
                             "complete")
            args.output_dir = root / "repeat"
            repeated = conversion.run(args)
            self.assertEqual(manifest["outputs"], repeated["outputs"])
            self.assertEqual(originals, [path.read_bytes() for path in (fineweb, kubernetes)])
            with self.assertRaisesRegex(InspectionError, "already exists"):
                conversion.run(args)

    def test_reader_failure_persists_partial_counts_without_completion_manifest(self):
        def broken_reader(*args):
            yield Document("One usable document", {})
            raise InspectionError("Source byte budget exhausted")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fineweb, _ = self.fixtures(root)
            args = conversion.parse_args([
                "--source", "fineweb", "--fineweb-local", str(fineweb),
                "--output-dir", str(root / "run"), "--min-chars", "10",
            ])
            with patch.dict(conversion.SOURCES, {
                "fineweb": ("fineweb-edu-001.parquet", "fineweb-edu", broken_reader),
            }), self.assertRaisesRegex(InspectionError, "budget"):
                conversion.run(args)
            status = json.loads((args.output_dir / "run-status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["counts"]["fineweb"]["kept"], 1)
            self.assertEqual(status["sources"]["fineweb"]["source"], str(fineweb))
            self.assertFalse((args.output_dir / "manifest.json").exists())

    def test_no_usable_records_fails_and_empty_splits_can_be_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw.parquet"
            pq.write_table(pa.table({"text": ["x"]}), raw)
            args = conversion.parse_args([
                "--source", "fineweb", "--fineweb-local", str(raw),
                "--output-dir", str(root / "empty"),
            ])
            with self.assertRaisesRegex(InspectionError, "No usable documents"):
                conversion.run(args)
            self.assertEqual(json.loads((args.output_dir / "run-status.json").read_text())["status"],
                             "failed")
            pq.write_table(pa.table({"text": ["A single usable document."]}), raw)
            args.output_dir = root / "single"
            args.min_chars = 10
            args.publish = True
            container = MemoryContainer()
            with patch.object(conversion, "open_azure_publisher") as publisher:
                publisher.return_value.__enter__.return_value = AzurePretrainingPublisher(container)
                manifest = conversion.run(args)
            self.assertEqual(sorted(output["records"] for output in manifest["outputs"]), [0, 1])
            self.assertEqual(manifest["publication"]["status"], "complete")
            self.assertIn(b"", [data[0] for data in container.files.values()])

    def test_azure_provenance_and_explicit_publication_manifest_last(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fineweb, _ = self.fixtures(root)
            payload = fineweb.read_bytes()
            args = conversion.parse_args([
                "--source", "fineweb", "--output-dir", str(root / "run"),
                "--subscription", "Visual Studio Enterprise Subscription", "--publish",
                "--min-chars", "10",
            ])
            container = MemoryContainer()

            @contextmanager
            def source(*args):
                with RangeReader(len(payload), lambda start, size: payload[start:start + size],
                                 16 * MIB) as stream:
                    yield stream, {"source": "azure://kubelmstorage01/pretraining-data/raw",
                                   "etag": '"source-etag"', "last_modified": "2026-12-13"}

            with patch.object(conversion, "open_azure_source", side_effect=source) as opened, \
                    patch.object(conversion, "open_azure_publisher") as publisher:
                publisher.return_value.__enter__.return_value = AzurePretrainingPublisher(container)
                manifest = conversion.run(args)
            self.assertEqual(opened.call_args.args[-1], "Visual Studio Enterprise Subscription")
            self.assertEqual(manifest["sources"]["fineweb"]["etag"], '"source-etag"')
            self.assertEqual(manifest["publication"]["status"], "complete")
            self.assertEqual(container.uploads[-1][0], MANIFEST_BLOB)
            for _, options in container.uploads:
                self.assertFalse(options["overwrite"])
                self.assertTrue(options["validate_content"])
            cloud = json.loads(container.files[MANIFEST_BLOB][0])
            self.assertEqual(cloud, manifest)
            self.assertEqual(cloud["source_attribution"]["fineweb"]["license"], "ODC-By-1.0")
            self.assertNotIn("kubernetes", cloud["source_attribution"])
            self.assertEqual(json.loads((args.output_dir / "manifest.json").read_text()), manifest)

    def test_conflicting_destination_blocks_before_source_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = conversion.parse_args(["--output-dir", str(root / "run"), "--publish"])
            container = MemoryContainer()
            container.files[MANIFEST_BLOB] = (b"existing manifest", {})
            with patch.object(conversion, "open_azure_publisher") as publisher, \
                    patch.object(conversion, "open_azure_source") as source:
                publisher.return_value.__enter__.return_value = AzurePretrainingPublisher(container)
                with self.assertRaisesRegex(InspectionError, "already exists"):
                    conversion.run(args)
            source.assert_not_called()
            self.assertEqual(container.uploads, [])
            self.assertEqual(container.files[MANIFEST_BLOB][0], b"existing manifest")

    def test_partial_publication_fails_without_cloud_completion_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fineweb, kubernetes = self.fixtures(root)
            args = self.arguments(root, fineweb, kubernetes, "--publish")
            container = MemoryContainer()
            container.fail_on = "processed-fineweb-validation.jsonl"
            with patch.object(conversion, "open_azure_publisher") as publisher:
                publisher.return_value.__enter__.return_value = AzurePretrainingPublisher(container)
                with self.assertRaisesRegex(InspectionError, "unconfirmed"):
                    conversion.run(args)
            self.assertIn("processed-fineweb-train.jsonl", container.files)
            self.assertNotIn(MANIFEST_BLOB, container.files)
            status = json.loads((args.output_dir / "run-status.json").read_text())
            self.assertEqual(status["status"], "failed")
            manifest = json.loads((args.output_dir / "manifest.json").read_text())
            self.assertEqual(manifest["publication"]["status"], "pending")

    def test_publication_rejects_staged_changes_races_and_size_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "processed-fineweb-train.jsonl"
            path.write_bytes(b'{"text":"example"}\n')
            expected = {"file": path.name, "size_bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            container = MemoryContainer()
            publisher = AzurePretrainingPublisher(container)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(InspectionError, "changed"):
                publisher.upload_file(path, expected)
            self.assertFalse(container.files)
            path.write_bytes(b'{"text":"example"}\n')
            container.race_on = path.name
            with self.assertRaises(ResourceExistsError):
                publisher.upload_file(path, expected)
            self.assertEqual(container.files[path.name][0], b"concurrent writer")
            container.files.clear()
            container.race_on = None
            container.corrupt_size = path.name
            with self.assertRaisesRegex(InspectionError, "verification failed"):
                publisher.upload_file(path, expected)

    def test_manifest_verification_failure_is_not_local_publication_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fineweb, kubernetes = self.fixtures(root)
            args = self.arguments(root, fineweb, kubernetes, "--publish")
            container = MemoryContainer()
            container.corrupt_size = MANIFEST_BLOB
            with patch.object(conversion, "open_azure_publisher") as publisher:
                publisher.return_value.__enter__.return_value = AzurePretrainingPublisher(container)
                with self.assertRaisesRegex(InspectionError, "manifest verification failed"):
                    conversion.run(args)
            self.assertIn(MANIFEST_BLOB, container.files)
            self.assertEqual(json.loads((args.output_dir / "run-status.json").read_text())["status"],
                             "failed")
            self.assertEqual(json.loads((args.output_dir / "manifest.json").read_text())
                             ["publication"]["status"], "pending")

    def test_output_names_cannot_target_raw_blobs_or_nested_paths(self):
        for name in ("fineweb-edu-001.parquet", "../processed-data.jsonl",
                     "processed-sub/data.jsonl", "processed-sub\\data.jsonl"):
            with self.subTest(name=name), self.assertRaises(InspectionError):
                validate_blob_name(name)

    def test_publication_reports_safe_http_error_details(self):
        error = HttpResponseError("Server message is not safe to log")
        error.status_code = 403
        error.error_code = "AuthorizationPermissionMismatch"
        publisher = AzurePretrainingPublisher(MemoryContainer())
        with patch.object(publisher, "upload_file", side_effect=error):
            with self.assertRaisesRegex(InspectionError, "HTTP 403, code AuthorizationPermissionMismatch") as caught:
                publisher.publish(Path("."), {"outputs": [{"file": "processed-test.jsonl"}]})
        self.assertNotIn("Server message", str(caught.exception))

    def test_publisher_uses_only_explicit_cli_identity_and_bounded_transfer_settings(self):
        with patch("publish_pretraining_jsonl_to_azure.open_azure_credential") as credential, \
                patch("azure.storage.blob.ContainerClient") as client:
            with open_azure_publisher("Visual Studio Enterprise Subscription"):
                pass
        credential.assert_called_once_with("Visual Studio Enterprise Subscription")
        options = client.call_args.kwargs
        self.assertEqual(options["container_name"], "pretraining-data")
        self.assertEqual(options["max_single_put_size"], 4 * MIB)
        self.assertEqual(options["max_block_size"], 4 * MIB)
        self.assertIs(options["credential"], credential.return_value.__enter__.return_value)


if __name__ == "__main__":
    unittest.main()
