from dataclasses import replace
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

from training_data_loader.entities.token_sources import LocalTokenSource, TokenizerIdentity
from training_data_loader.handlers.create_training_data_loader import create_training_data_loader
from training_data_loader.repositories.local_token_document_repository import LocalTokenDocumentRepository
from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.repositories.read_profiling_config import read_profiling_config
from training_data_loader.services.create_next_token_sequences import create_next_token_sequences
from training_data_loader.services.profile_token_documents import (
    profile_token_documents,
    summarize_split_profiles,
)


class PackedTokenSequenceTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(read_loader_config(), context_length=4, batch_size=2)
        self.eos_id = 31
        self.identity = TokenizerIdentity("fixture", "fixture", frozenset(range(32)), self.eos_id)

    def windows(self, documents, config=None):
        return list(create_next_token_sequences(
            documents, config or self.config, eos_token_id=self.eos_id,
        ))

    def test_eos_boundaries_shift_once_and_only_final_tail_is_padded(self):
        documents = [[1, 2], [3, 4, 5]]
        windows = self.windows(documents)
        self.assertEqual(documents, [[1, 2], [3, 4, 5]])
        self.assertEqual(windows, [
            ([1, 2, 31, 3], [2, 31, 3, 4]),
            ([4, 5, 0, 0], [5, 31, -100, -100]),
        ])
        stream = [1, 2, 31, 3, 4, 5, 31]
        pairs = [
            (input_id, target_id)
            for inputs, targets in windows
            for input_id, target_id in zip(inputs, targets)
            if target_id != self.config.ignore_index
        ]
        self.assertEqual(pairs, list(zip(stream, stream[1:])))

    def test_exact_fit_single_token_documents_and_long_documents(self):
        self.assertEqual(self.windows([[1, 2, 3, 4]]), [
            ([1, 2, 3, 4], [2, 3, 4, 31]),
        ])
        self.assertEqual(self.windows([[1], [2]]), [
            ([1, 31, 2, 0], [31, 2, 31, -100]),
        ])
        documents = [list(range(13)), [20, 21]]
        stream = [*range(13), 31, 20, 21, 31]
        pairs = [
            (input_id, target_id)
            for inputs, targets in self.windows(documents)
            for input_id, target_id in zip(inputs, targets)
            if target_id != self.config.ignore_index
        ]
        self.assertEqual(pairs, list(zip(stream, stream[1:])))
        self.assertEqual(self.windows([[1], [2]], replace(self.config, context_length=1)), [
            ([1], [31]), ([31], [2]), ([2], [31]),
        ])

    def test_streaming_stops_reading_after_enough_documents_for_a_window(self):
        visited = []

        def documents():
            for index in range(1000):
                visited.append(index)
                yield [1, 2]

        iterator = create_next_token_sequences(
            documents(), self.config, eos_token_id=self.eos_id,
        )
        try:
            next(iterator)
            self.assertEqual(visited, [0, 1])
        finally:
            iterator.close()
        with self.assertRaisesRegex(ValueError, "empty"):
            self.windows([[]])

    def test_repository_boundaries_do_not_flush_training_packing_buffer(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"part-{index}.jsonl" for index in range(2)]
            paths[0].write_bytes(b"[1,2]\n")
            paths[1].write_bytes(b"[3,4]\n")
            config = replace(self.config, context_length=3)
            with patch(
                "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
                return_value=self.identity,
            ):
                loader = create_training_data_loader(
                    [LocalTokenSource(path, "train") for path in paths],
                    split="train", config=config,
                )
                validation_loader = create_training_data_loader(
                    [LocalTokenSource(paths[1], "validation")], split="validation", config=config,
                )
            train_inputs, train_targets = next(iter(loader))
            self.assertEqual(train_inputs.tolist(), [[1, 2, 31], [3, 4, 0]])
            self.assertEqual(train_targets.tolist(), [[2, 31, 3], [4, 31, -100]])
            validation_inputs, validation_targets = next(iter(validation_loader))
            self.assertEqual(validation_inputs.tolist(), [[3, 4, 0]])
            self.assertEqual(validation_targets.tolist(), [[4, 31, -100]])

    def test_packed_full_context_batch_has_no_padding_or_dropped_tokens(self):
        config = read_loader_config()
        tokens = [index % self.eos_id for index in range(config.context_length * config.batch_size)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.jsonl"
            path.write_text(json.dumps(tokens) + "\n", encoding="utf-8")
            with patch(
                "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
                return_value=self.identity,
            ):
                batches = list(create_training_data_loader(
                    [LocalTokenSource(path, "train")], split="train", config=config,
                ))
        self.assertEqual(len(batches), 1)
        inputs, targets = batches[0]
        self.assertEqual(tuple(inputs.shape), (config.batch_size, config.context_length))
        self.assertEqual(inputs.flatten().tolist(), tokens)
        self.assertEqual(targets.flatten().tolist(), tokens[1:] + [self.eos_id])

    def test_profile_recomputes_packed_windows_across_sources_and_isolates_splits(self):
        config = replace(self.config, context_length=3)
        profiling = read_profiling_config()
        with tempfile.TemporaryDirectory() as directory:
            profiles = []
            total_windows = 0
            for index, split in enumerate(("train", "train", "validation")):
                path = Path(directory) / f"source-{index}.jsonl"
                path.write_bytes(b"[0,1,2,3,4]\n[8,9]\n[10]\n")
                repository = LocalTokenDocumentRepository(LocalTokenSource(path, split), config)
                profile = profile_token_documents(
                    repository, self.identity, config, profiling, deadline=perf_counter() + 30,
                )
                self.assertEqual(profile["tokens"], 8)
                self.assertEqual(profile["inserted_eos_tokens"], 3)
                self.assertEqual(profile["next_token_pairs"], 10)
                self.assertEqual(profile["windows"], 4)
                self.assertEqual(profile["document_bounded_baseline"]["padding_slots"], 4)
                profiles.append(profile)
                if split == "train":
                    total_windows += profile["windows"]
        summary = summarize_split_profiles(profiles, config)
        self.assertEqual(summary["train"]["tokens"], 16)
        self.assertEqual(summary["train"]["stream_tokens"], 22)
        self.assertEqual(summary["train"]["next_token_pairs"], 21)
        self.assertEqual(summary["train"]["windows"], 7)
        self.assertNotEqual(summary["train"]["windows"], total_windows)
        self.assertEqual(summary["train"]["padding_slots"], 0)
        self.assertEqual(summary["validation"]["stream_tokens"], 11)
        self.assertEqual(summary["validation"]["padding_slots"], 2)


if __name__ == "__main__":
    unittest.main()
