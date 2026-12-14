import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import inventory
from archive_inspector import ExpandedReader, safe_member
from sources import InspectionError, MIB, RangeReader


class InspectionTests(unittest.TestCase):
    def inspect_bytes(self, data, name, *flags):
        args = inventory.parse_args(["--blob", name, *flags])
        source = RangeReader(
            len(data), lambda offset, length: data[offset:offset + length],
            args.max_read_mib * MIB,
        )
        return inventory.inspect(source, name, args)

    def test_zip_lists_and_samples_english_docs_with_code(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("website/LICENSE", "License for review")
            archive.writestr("website/content/fr/docs/a.md", "French")
            archive.writestr("website/content/en/docs/a.md", "```yaml\nkind: Pod\n```")
        result = self.inspect_bytes(output.getvalue(), "docs.zip", "--samples", "1")
        self.assertEqual(result["english_docs_files"], 1)
        self.assertEqual(result["samples"][0]["text"], "```yaml\nkind: Pod\n```")
        self.assertEqual(result["file_count"], 3)
        self.assertEqual(result["license_paths"], ["website/LICENSE"])

    def test_rejects_unsafe_paths(self):
        for name in ("../escape", "/absolute", "C:\\escape", "a\\..\\escape"):
            with self.subTest(name=name), self.assertRaises(InspectionError):
                safe_member(name)

    def test_rejects_zip_symlink(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            member = zipfile.ZipInfo("link")
            member.external_attr = 0o120777 << 16
            archive.writestr(member, "target")
        with self.assertRaisesRegex(InspectionError, "symlink"):
            self.inspect_bytes(output.getvalue(), "link.zip")

    def test_tar_and_tar_gz_without_extracting(self):
        for mode, name in (("w", "docs.tar"), ("w:gz", "docs.tar.gz")):
            with self.subTest(mode=mode):
                output = io.BytesIO()
                with tarfile.open(fileobj=output, mode=mode) as archive:
                    member = tarfile.TarInfo("content/en/docs/pod.md")
                    payload = b"Pod documentation"
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
                result = self.inspect_bytes(output.getvalue(), name)
                self.assertEqual(result["file_count"], 1)
                self.assertEqual(result["samples"][0]["text"], "Pod documentation")

    def test_source_and_expansion_limits_fail_explicitly(self):
        source = RangeReader(100, lambda start, size: b"x" * size, 10, 4)
        with self.assertRaises(InspectionError):
            source.read(12)
        expanded = ExpandedReader(io.BytesIO(b"x" * 20), 10)
        with self.assertRaisesRegex(InspectionError, "Expanded"):
            expanded.read(20)

    def test_unknown_format_fails(self):
        with self.assertRaisesRegex(InspectionError, "Unsupported format"):
            self.inspect_bytes(b"not an archive", "unknown.bin")

    def test_parquet_schema_count_and_bounded_samples(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        output = io.BytesIO()
        pq.write_table(pa.table({"text": ["one", "two", "three", "four"],
                                 "score": [1, 2, 3, 4]}), output)
        result = self.inspect_bytes(output.getvalue(), "sample.parquet", "--samples", "2")
        self.assertEqual(result["row_count"], 4)
        self.assertEqual(result["sampled_columns"], ["text"])
        self.assertEqual(result["samples"], [{"text": "one"}, {"text": "two"}])
        self.assertEqual([field["name"] for field in result["schema"]], ["text", "score"])

    def test_azure_uses_existing_identity_and_etag_pinned_ranges(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("content/en/docs/a.md", "Example")
        payload = output.getvalue()
        args = inventory.parse_args(["--blob", "website-main.zip"])
        account = Mock(returncode=0, stdout=(
            '{"name":"Visual Studio Enterprise Subscription","id":"test-subscription"}'
        ))
        properties = Mock(size=len(payload), etag='"test-etag"')
        client = Mock()
        client.get_blob_properties.return_value = properties
        client.download_blob.side_effect = lambda **kwargs: Mock(
            readall=lambda: payload[kwargs["offset"]:kwargs["offset"] + kwargs["length"]]
        )
        with patch("sources.subprocess.run", return_value=account) as run, \
                patch("azure.identity.AzureCliCredential") as credential, \
                patch("azure.storage.blob.BlobClient", return_value=client):
            result = inventory.inspect_source(args)
        self.assertEqual(result["file_count"], 1)
        self.assertEqual(run.call_args.args[0][:3], ["az", "account", "show"])
        credential.assert_called_once_with(subscription="test-subscription")
        for call in client.download_blob.call_args_list:
            self.assertEqual(call.kwargs["etag"], '"test-etag"')
            self.assertIsNotNone(call.kwargs["match_condition"])
        client.close.assert_called_once()
        credential.return_value.close.assert_called_once()

    def test_wrong_subscription_stops_before_blob_access(self):
        account = Mock(returncode=0, stdout='{"name":"Other","id":"other"}')
        with patch("sources.subprocess.run", return_value=account), \
                patch("azure.storage.blob.BlobClient") as blob, \
                self.assertRaisesRegex(InspectionError, "subscription"):
            inventory.inspect_source(inventory.parse_args(["--blob", "website-main.zip"]))
        blob.assert_not_called()

    def test_explicit_subscription_scopes_reads_without_changing_default(self):
        account = Mock(returncode=1)
        with patch("sources.subprocess.run", return_value=account) as run, \
                self.assertRaisesRegex(InspectionError, "account check failed"):
            inventory.inspect_source(inventory.parse_args([
                "--blob", "website-main.zip",
                "--subscription", "Visual Studio Enterprise Subscription",
            ]))
        command = run.call_args.args[0]
        self.assertEqual(command[:3], ["az", "account", "show"])
        self.assertEqual(command[-2:], ["--subscription", "Visual Studio Enterprise Subscription"])

    def test_local_cli_writes_report_once_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "docs.zip"
            report = Path(directory) / "report.json"
            with zipfile.ZipFile(source, "w") as archive:
                archive.writestr("content/en/docs/a.md", "Example")
            original = source.read_bytes()
            args = ["--local", str(source), "--report", str(report)]
            self.assertEqual(inventory.main(args), 0)
            saved = report.read_bytes()
            self.assertEqual(json.loads(saved)["samples"][0]["text"], "Example")
            with patch("sys.stderr", new_callable=io.StringIO) as errors:
                self.assertEqual(inventory.main(args), 1)
            self.assertIn("already exists", errors.getvalue())
            self.assertEqual(report.read_bytes(), saved)
            self.assertEqual(source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
