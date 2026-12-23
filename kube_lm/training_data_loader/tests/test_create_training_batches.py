from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as functional

from training_data_loader.entities.token_sources import LocalTokenSource, TokenizerIdentity
from training_data_loader.handlers.create_training_data_loader import create_training_data_loader
from training_data_loader.repositories.read_loader_config import read_loader_config


class TrainingBatchTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(
            read_loader_config(), context_length=3, batch_size=2, sequence_mode="document",
        )
        self.tokenizer = TokenizerIdentity("fixture", "fixture-version", frozenset(range(32)))
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "tokens.jsonl"
        self.path.write_bytes(b"[1,2,3,4,5]\n[10,11,12]\n")

    def make_loader(self, sources=None):
        if sources is None:
            sources = [LocalTokenSource(self.path, "train")]
        with patch(
            "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
            return_value=self.tokenizer,
        ):
            return create_training_data_loader(sources, split="train", config=self.config)

    def test_exact_alignment_cpu_dtype_partial_batch_and_repeatable_epoch(self):
        loader = self.make_loader()
        for _ in range(2):
            batches = list(loader)
            self.assertEqual([tuple(inputs.shape) for inputs, _ in batches], [(2, 3), (1, 3)])
            inputs, targets = batches[0]
            self.assertIsInstance(batches[0], tuple)
            self.assertEqual(inputs.tolist(), [[1, 2, 3], [4, 0, 0]])
            self.assertEqual(targets.tolist(), [[2, 3, 4], [5, -100, -100]])
            self.assertEqual(inputs.dtype, torch.int64)
            self.assertEqual(targets.dtype, torch.int64)
            self.assertEqual(inputs.device.type, "cpu")
            self.assertEqual(batches[1][0].tolist(), [[10, 11, 0]])
            self.assertEqual(batches[1][1].tolist(), [[11, 12, -100]])

    def test_padding_is_ignored_by_pytorch_loss_without_another_shift(self):
        _, targets = next(iter(self.make_loader()))
        logits = torch.zeros((*targets.shape, 32), requires_grad=True)
        loss = functional.cross_entropy(
            logits.reshape(-1, 32), targets.reshape(-1), ignore_index=self.config.ignore_index,
        )
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertEqual(torch.count_nonzero(logits.grad[targets == self.config.ignore_index]), 0)
        self.assertGreater(torch.count_nonzero(logits.grad[targets != self.config.ignore_index]), 0)

    def test_configured_full_context_and_batch_size_propagate_to_tensors(self):
        config = replace(read_loader_config(), sequence_mode="document")
        document = [index % 32 for index in range(config.context_length + 1)]
        self.path.write_text(
            (json.dumps(document) + "\n") * config.batch_size, encoding="utf-8",
        )
        with patch(
            "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
            return_value=self.tokenizer,
        ):
            loader = create_training_data_loader(
                [LocalTokenSource(self.path, "train")], split="train", config=config,
            )
        batches = list(loader)
        self.assertEqual(len(batches), 1)
        inputs, targets = batches[0]
        self.assertEqual(tuple(inputs.shape), (config.batch_size, config.context_length))
        self.assertEqual(tuple(targets.shape), tuple(inputs.shape))
        self.assertEqual(inputs[0].tolist(), document[:-1])
        self.assertEqual(targets[0].tolist(), document[1:])

    def test_mixed_splits_duplicate_sources_and_missing_sources_fail_before_tokenizer_load(self):
        for sources in (
            [],
            [LocalTokenSource(self.path, "train"), LocalTokenSource(self.path, "validation")],
            [LocalTokenSource(self.path, "train"), LocalTokenSource(self.path, "train")],
        ):
            with self.subTest(sources=sources), patch(
                "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
            ) as tokenizer:
                with self.assertRaises(ValueError):
                    create_training_data_loader(sources, split="train", config=self.config)
                tokenizer.assert_not_called()

    def test_multiworker_usage_fails_instead_of_duplicating_documents(self):
        loader = self.make_loader()
        with patch(
            "training_data_loader.services.create_training_batches.get_worker_info",
            return_value=object(),
        ), self.assertRaisesRegex(RuntimeError, "num_workers=0"):
            list(loader)


if __name__ == "__main__":
    unittest.main()
