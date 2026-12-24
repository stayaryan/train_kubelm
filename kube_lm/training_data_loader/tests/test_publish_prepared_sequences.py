from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from data_engineering.sources import InspectionError

from training_data_loader.repositories.azure_prepared_artifact_repository import AzurePreparedArtifactRepository
from training_data_loader.services.cache_prepared_sequences import cache_prepared_sequences
from training_data_loader.services.publish_prepared_sequences import publish_prepared_sequences

import test_prepared_sequences


class InMemoryArtifactStore:
    def __init__(self):
        self.blobs = {}
        self.calls = []
        self.fail_file = None

    def check_destinations(self, names):
        if any(name in self.blobs for name in names):
            raise InspectionError("Destination already exists")

    def upload_file(self, path, expected):
        if expected.file == self.fail_file:
            raise OSError("Simulated interrupted upload")
        self.calls.append(("file", expected.file))
        self.blobs[expected.file] = path.read_bytes()
        return f"etag-{expected.split}"

    def upload_manifest(self, name, payload):
        self.calls.append(("manifest", name))
        self.blobs[name] = payload

    def read_manifest(self, name, max_bytes):
        return self.blobs[name]

    def download_file(self, directory, expected, etag):
        if etag != f"etag-{expected.split}":
            raise InspectionError("Wrong revision")
        (directory / expected.file).write_bytes(self.blobs[expected.file])


class PreparedPublicationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_prepared_sequences.PreparedSequenceTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.store = InMemoryArtifactStore()

    def test_manifest_is_last_and_downloaded_cache_can_be_opened_without_raw_data(self):
        path, _ = self.fixture.prepare()
        published = publish_prepared_sequences(
            self.store, path, self.fixture.config, self.fixture.prepared_config,
        )
        self.assertEqual(self.store.calls[-1], ("manifest", path.name))
        self.assertEqual(len(self.store.calls), 3)
        self.assertEqual(published.publication.status, "complete")
        cached = self.fixture.root / "cached"
        cached.mkdir()
        local_manifest = cache_prepared_sequences(
            self.store, path.name, cached, self.fixture.config, self.fixture.prepared_config,
        )
        with self.fixture.open(local_manifest) as loader:
            self.assertEqual(len(loader.dataset), 2)
        with self.assertRaisesRegex(InspectionError, "exists"):
            publish_prepared_sequences(
                self.store, path, self.fixture.config, self.fixture.prepared_config,
            )

    def test_sample_and_interrupted_upload_never_publish_completion_manifest(self):
        sample_path, _ = self.fixture.prepare("sample", sample_sequences=1)
        with self.assertRaisesRegex(ValueError, "complete"):
            publish_prepared_sequences(
                self.store, sample_path, self.fixture.config, self.fixture.prepared_config,
            )
        self.assertEqual(self.store.calls, [])
        path, manifest = self.fixture.prepare()
        self.store.fail_file = manifest.splits["validation"].file
        with self.assertRaises(OSError):
            publish_prepared_sequences(
                self.store, path, self.fixture.config, self.fixture.prepared_config,
            )
        self.assertNotIn(path.name, self.store.blobs)

    def test_incompatible_context_is_rejected_before_publication_or_data_download(self):
        path, _ = self.fixture.prepare()
        wrong_config = replace(self.fixture.config, context_length=5)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            publish_prepared_sequences(
                self.store, path, wrong_config, self.fixture.prepared_config,
            )
        self.assertEqual(self.store.calls, [])
        publish_prepared_sequences(
            self.store, path, self.fixture.config, self.fixture.prepared_config,
        )
        directory = self.fixture.root / "wrong-context-cache"
        directory.mkdir()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            cache_prepared_sequences(
                self.store, path.name, directory, wrong_config, self.fixture.prepared_config,
            )
        self.assertEqual(list(directory.iterdir()), [])

    def test_real_azure_adapter_pins_revisions_and_rejects_bad_download_checksum(self):
        path, manifest = self.fixture.prepare()
        expected = manifest.splits["train"]
        payload = (path.parent / expected.file).read_bytes()
        container = MagicMock()
        blob = container.get_blob_client.return_value.__enter__.return_value
        blob.get_blob_properties.return_value = SimpleNamespace(
            etag="published-etag", size=expected.size_bytes,
            metadata={"sha256": expected.sha256},
        )
        blob.download_blob.return_value.chunks.return_value = iter([payload])
        repository = AzurePreparedArtifactRepository(
            container, self.fixture.prepared_config.transfer_chunk_bytes,
        )
        output = self.fixture.root / "download"
        output.mkdir()
        repository.download_file(output, expected, "published-etag")
        self.assertEqual((output / expected.file).read_bytes(), payload)
        self.assertEqual(blob.download_blob.call_args.kwargs["etag"], "published-etag")
        broken = self.fixture.root / "broken"
        broken.mkdir()
        blob.download_blob.return_value.chunks.return_value = iter([b"corrupt"])
        with self.assertRaisesRegex(InspectionError, "checksum"):
            repository.download_file(broken, expected, "published-etag")
        self.assertFalse((broken / expected.file).exists())
        with self.assertRaisesRegex(InspectionError, "receipt"):
            repository.download_file(broken, expected, "changed-etag")

    def test_real_azure_adapter_never_overwrites_or_publishes_changed_staging(self):
        path, manifest = self.fixture.prepare()
        container = MagicMock()
        blob = container.get_blob_client.return_value.__enter__.return_value
        blob.exists.return_value = True
        repository = AzurePreparedArtifactRepository(
            container, self.fixture.prepared_config.transfer_chunk_bytes,
        )
        with self.assertRaisesRegex(InspectionError, "exists"):
            repository.check_destinations([manifest.splits["train"].file])
        item = manifest.splits["train"]
        blob.get_blob_properties.return_value = SimpleNamespace(
            etag="uploaded", size=item.size_bytes, metadata={"sha256": item.sha256},
        )
        repository.upload_file(path.parent / item.file, item)
        self.assertFalse(blob.upload_blob.call_args.kwargs["overwrite"])
        with self.assertRaisesRegex(InspectionError, "changed"):
            repository.upload_file(path.parent / item.file, replace(item, sha256="0" * 64))


if __name__ == "__main__":
    unittest.main()
