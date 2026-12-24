from dataclasses import asdict, replace
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from data_engineering.sources import InspectionError

from training_data_loader.entities.token_sources import LocalTokenSource, TokenizerIdentity
from training_data_loader.handlers.open_prepared_data_loader import open_prepared_data_loader
from training_data_loader.repositories.calculate_file_sha256 import calculate_file_sha256
from training_data_loader.repositories.local_token_document_repository import LocalTokenDocumentRepository
from training_data_loader.repositories.read_and_write_prepared_manifest import (
    parse_prepared_manifest, read_prepared_manifest, write_prepared_manifest,
)
from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.repositories.read_prepared_data_config import read_prepared_data_config
from training_data_loader.repositories.read_profiling_config import read_profiling_config
from training_data_loader.repositories.write_prepared_sequence_array import write_prepared_sequence_array
from training_data_loader.services.prepare_token_sequence_arrays import prepare_token_sequence_arrays
from training_data_loader.services.create_prepared_training_batches import PreparedNextTokenDataset
from training_data_loader.services.profile_token_documents import (
    profile_token_documents, summarize_split_profiles,
)


class PreparedSequenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = replace(read_loader_config(), context_length=4, batch_size=8)
        self.prepared_config = read_prepared_data_config()
        self.identity = TokenizerIdentity(
            self.config.encoding_name, version("tiktoken"), frozenset(range(32)), 31,
        )
        self.repositories = []
        profiles = []
        for index, (split, tokens) in enumerate((
            ("train", [1, 2]), ("train", [3, 4]),
            ("validation", [10, 11, 12]), ("validation", [13, 14]),
        )):
            path = self.root / f"source-{index}.jsonl"
            path.write_text(json.dumps(tokens) + "\n", encoding="utf-8")
            repository = LocalTokenDocumentRepository(LocalTokenSource(path, split), self.config)
            self.repositories.append(repository)
            profiles.append(profile_token_documents(
                repository, self.identity, self.config, read_profiling_config(),
                deadline=perf_counter() + 30,
            ))
        self.profile = {
            "status": "complete", "report_format_version": 2,
            "loader_config": asdict(self.config),
            "tokenizer": {
                "encoding": self.identity.encoding_name,
                "tiktoken_version": self.identity.tiktoken_version, "eos_token_id": 31,
            },
            "sources": profiles, "splits": summarize_split_profiles(profiles, self.config),
        }

    def prepare(self, name="prepared", sample_sequences=None):
        directory = self.root / name
        directory.mkdir()
        manifest = prepare_token_sequence_arrays(
            self.repositories, self.identity, self.config, self.prepared_config,
            self.profile, directory, sample_sequences=sample_sequences,
        )
        suffix = "-sample" if sample_sequences is not None else ""
        path = directory / f"{self.prepared_config.artifact_prefix}-sequences-4{suffix}-manifest.json"
        write_prepared_manifest(path, manifest)
        return path, manifest

    def open(self, path, split="train", **kwargs):
        return open_prepared_data_loader(
            path, split=split, config=self.config,
            prepared_config=self.prepared_config, **kwargs,
        )

    def test_prepared_rows_match_packed_stream_with_explicit_dtype_and_tail(self):
        path, manifest = self.prepare()
        with (path.parent / manifest.splits["train"].file).open("rb") as stream:
            array = np.load(stream, allow_pickle=False)
        self.assertEqual(array.dtype.str, "<u4")
        self.assertEqual(array.shape, (2, 5))
        self.assertEqual(array.tolist(), [[1, 2, 31, 3, 4], [4, 31, 0, 0, 0]])
        self.assertEqual(manifest.splits["train"].final_valid_targets, 1)
        self.assertEqual(read_prepared_manifest(path, self.prepared_config.manifest_max_bytes), manifest)
        for index, tokens in enumerate(([1, 2], [3, 4], [10, 11, 12], [13, 14])):
            self.assertEqual(json.loads((self.root / f"source-{index}.jsonl").read_text()), tokens)

    def test_runtime_shuffles_without_replacement_and_masks_without_corrupting_inputs(self):
        path, _ = self.prepare()
        epoch_orders = []
        with self.open(path) as loader:
            self.assertIsInstance(loader.sampler, RandomSampler)
            self.assertFalse(loader.sampler.replacement)
            for _ in range(2):
                order = []
                for inputs, targets in loader:
                    self.assertEqual(tuple(inputs.shape), (2, 4))
                    self.assertEqual(inputs.dtype, torch.int64)
                    self.assertEqual(targets.dtype, torch.int64)
                    self.assertEqual(inputs.device.type, "cpu")
                    self.assertTrue(bool((inputs >= 0).all()))
                    for row, target in zip(inputs, targets):
                        order.append(row[0].item())
                        if row[0].item() == 4:
                            self.assertEqual(row.tolist(), [4, 0, 0, 0])
                            self.assertEqual(target.tolist(), [31, -100, -100, -100])
                        else:
                            self.assertEqual(target.tolist(), [2, 31, 3, 4])
                self.assertEqual(sorted(order), [1, 4])
                epoch_orders.append(order)
        with self.open(path) as loader:
            self.assertEqual(next(iter(loader))[0][:, 0].tolist(), epoch_orders[0])
        with self.open(path, "validation") as loader:
            self.assertIsInstance(loader.sampler, SequentialSampler)
            self.assertEqual(next(iter(loader))[0][:, 0].tolist(), [10, 13])

    def test_loading_needs_no_raw_sources_and_checks_configuration_and_corruption(self):
        path, manifest = self.prepare()
        for source in self.root.glob("source-*.jsonl"):
            source.unlink()
        with self.open(path) as loader:
            self.assertEqual(len(loader.dataset), 2)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            with open_prepared_data_loader(
                path, split="train", config=replace(self.config, context_length=5),
                prepared_config=self.prepared_config,
            ):
                pass
        data_path = path.parent / manifest.splits["train"].file
        with data_path.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "checksum"):
            with self.open(path):
                pass

    def test_valid_zero_token_targets_are_not_confused_with_padding(self):
        class FixtureRows:
            context_length = 4
            sequences = 1
            final_valid_targets = 2

            def read_sequence(self, index):
                return np.array([1, 0, 31, 0, 0], dtype=np.int64)

        dataset = PreparedNextTokenDataset(FixtureRows(), self.config)
        inputs, targets = dataset[0]
        self.assertEqual(inputs.tolist(), [1, 0, 0, 0])
        self.assertEqual(targets.tolist(), [0, 31, -100, -100])

    def test_sample_is_explicit_and_never_accepted_as_full_dataset_by_default(self):
        path, manifest = self.prepare(sample_sequences=1)
        self.assertEqual(manifest.status, "sample")
        self.assertEqual(manifest.splits["train"].sequences, 1)
        self.assertIsNone(manifest.splits["train"].raw_tokens)
        self.assertIn("-sample", path.name)
        with self.assertRaisesRegex(ValueError, "sample"):
            with self.open(path):
                pass
        with self.open(path, allow_sample=True) as loader:
            self.assertEqual(next(iter(loader))[0].tolist(), [[1, 2, 31, 3]])

    def test_changed_profile_source_and_invalid_counts_do_not_complete(self):
        self.repositories[0].source.path.write_bytes(b"[1,2,3]\n")
        output = self.root / "failed"
        output.mkdir()
        with self.assertRaisesRegex(InspectionError, "changed"):
            prepare_token_sequence_arrays(
                self.repositories, self.identity, self.config, self.prepared_config,
                self.profile, output,
            )
        self.assertEqual(list(output.glob("*manifest.json")), [])

    def test_writer_refuses_incomplete_counts_and_existing_destinations(self):
        path = self.root / "processed-invalid.npy"
        with self.assertRaisesRegex(ValueError, "sequence count"):
            write_prepared_sequence_array(
                path, iter([[1, 2, 3]]), sequences=2, context_length=4, pad_token_id=0,
            )
        self.assertFalse(path.exists())
        path.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            write_prepared_sequence_array(
                path, iter([[1, 2, 3]]), sequences=1, context_length=4, pad_token_id=0,
            )
        self.assertEqual(path.read_bytes(), b"existing")

    def test_invalid_manifest_paths_and_wrong_numpy_header_are_rejected(self):
        path, manifest = self.prepare()
        values = json.loads(path.read_text())
        values["splits"]["train"]["file"] = "../outside.npy"
        with self.assertRaises(ValueError):
            parse_prepared_manifest(json.dumps(values).encode())
        item = manifest.splits["train"]
        data_path = path.parent / item.file
        with data_path.open("wb") as stream:
            np.save(stream, np.zeros((2, 6), dtype="<u4"), allow_pickle=False)
        changed = replace(
            item, size_bytes=data_path.stat().st_size,
            sha256=calculate_file_sha256(data_path, self.prepared_config.transfer_chunk_bytes),
        )
        other_path = path.parent / "wrong-header.json"
        write_prepared_manifest(
            other_path, replace(manifest, splits={**manifest.splits, "train": changed}),
        )
        with self.assertRaisesRegex(ValueError, "header"):
            with self.open(other_path):
                pass


if __name__ == "__main__":
    unittest.main()
