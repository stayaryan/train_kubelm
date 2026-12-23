from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch
import warnings

from data_engineering.sources import InspectionError

from training_data_loader.entities.token_sources import LocalTokenSource, TokenizerIdentity
from training_data_loader.handlers.profile_training_data import main
from training_data_loader.repositories.local_token_document_repository import LocalTokenDocumentRepository
from training_data_loader.repositories.read_loader_config import read_loader_config
from training_data_loader.repositories.read_profiling_config import read_profiling_config
from training_data_loader.repositories.write_profiling_report import write_profiling_report
from training_data_loader.services.benchmark_training_batches import benchmark_training_batches
from training_data_loader.services.profile_token_documents import (
    profile_token_documents,
    summarize_split_profiles,
)


class CorpusProfilingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "tokens.jsonl"
        self.path.write_bytes(b"[0,1,2,3,4]\n[8,9]\n[10]\n")
        self.config = replace(
            read_loader_config(), context_length=3, batch_size=2, sequence_mode="document",
        )
        self.profiling = replace(
            read_profiling_config(), length_bucket_upper_bounds=(1, 2, 4),
            benchmark_batches=4, progress_every_documents=2,
        )
        self.tokenizer = TokenizerIdentity("fixture", "fixture", frozenset(range(16)))

    def repository(self, split="train"):
        return LocalTokenDocumentRepository(LocalTokenSource(self.path, split), self.config)

    def profile(self, repository):
        return profile_token_documents(
            repository, self.tokenizer, self.config, self.profiling,
            deadline=perf_counter() + 30,
        )

    def test_exact_counts_histogram_and_padding_without_retaining_documents(self):
        progress = []
        profile = profile_token_documents(
            self.repository(), self.tokenizer, self.config, self.profiling,
            deadline=perf_counter() + 30, progress=lambda docs, tokens: progress.append((docs, tokens)),
        )
        self.assertEqual(profile["status"], "complete")
        self.assertEqual(profile["documents"], 3)
        self.assertEqual(profile["tokens"], 8)
        self.assertEqual(profile["next_token_pairs"], 5)
        self.assertEqual(profile["windows"], 3)
        self.assertEqual(profile["histogram_counts"], [1, 1, 0, 1])
        self.assertEqual(profile["padding_slots"], 4)
        self.assertAlmostEqual(profile["padding_fraction"], 4 / 9)
        self.assertEqual((profile["minimum_tokens"], profile["maximum_tokens"]), (1, 5))
        self.assertEqual(progress, [(2, 7)])
        self.assertEqual(profile["source"]["size_bytes"], self.path.stat().st_size)
        self.assertNotIn("token_ids", profile)

    def test_split_summaries_do_not_mix_train_and_validation(self):
        profiles = [self.profile(self.repository()), self.profile(self.repository("validation"))]
        summary = summarize_split_profiles(profiles, self.config)
        self.assertEqual(summary["train"]["tokens"], 8)
        self.assertEqual(summary["validation"]["tokens"], 8)
        self.assertEqual(summary["train"]["histogram_counts"], [1, 1, 0, 1])

    def test_real_loader_benchmark_measures_only_requested_prefix(self):
        profiling = replace(self.profiling, benchmark_batches=1)
        benchmark = benchmark_training_batches(
            [self.repository()], "train", self.tokenizer, self.config, profiling,
            deadline=perf_counter() + 30,
        )
        self.assertEqual(benchmark["measured_batches"], 1)
        self.assertEqual(benchmark["sequences"], 2)
        self.assertEqual(benchmark["valid_next_token_pairs"], 4)
        self.assertEqual(benchmark["token_slots"], 6)
        self.assertTrue(benchmark["reached_requested_batches"])
        self.assertGreater(benchmark["valid_pairs_per_second"], 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            benchmark = benchmark_training_batches(
                [self.repository()], "train", self.tokenizer, self.config, self.profiling,
                deadline=perf_counter() + 30,
            )
        self.assertEqual(benchmark["measured_batches"], 2)
        self.assertEqual(benchmark["valid_next_token_pairs"], 5)
        self.assertFalse(benchmark["reached_requested_batches"])

    def test_deadline_and_source_revision_changes_fail_explicitly(self):
        with self.assertRaises(TimeoutError):
            profile_token_documents(
                self.repository(), self.tokenizer, self.config, self.profiling,
                deadline=perf_counter() - 1,
            )
        repository = self.repository()
        self.profile(repository)
        self.path.write_bytes(b"[1,2]\n")
        with self.assertRaisesRegex(InspectionError, "changed"):
            self.profile(repository)

    def test_configuration_bounds_and_report_overwrite_protection(self):
        for overrides in (
            {"length_bucket_upper_bounds": (2, 1)},
            {"benchmark_batches": 0}, {"max_runtime_seconds": True},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(self.profiling, **overrides)
        output = Path(self.directory.name)
        write_profiling_report(output, "profile.json", {"status": "complete", "tokens": 8})
        with self.assertRaises(FileExistsError):
            write_profiling_report(output, "profile.json", {"tokens": 100})
        self.assertEqual(json.loads((output / "profile.json").read_text())["tokens"], 8)

    def test_command_persists_complete_reports_with_fake_cloud_composition(self):
        module = "training_data_loader.handlers.profile_training_data"
        output = Path(self.directory.name) / "run"
        with (
            patch(f"{module}.read_loader_config", return_value=self.config),
            patch(f"{module}.read_profiling_config", return_value=self.profiling),
            patch(f"{module}.load_tokenizer_identity", return_value=self.tokenizer),
            patch(f"{module}.open_azure_credential", return_value=nullcontext(object())),
            patch(f"{module}.create_token_repositories", return_value=[
                self.repository(), self.repository("validation"),
            ]),
            warnings.catch_warnings(),
            redirect_stdout(StringIO()),
        ):
            warnings.simplefilter("ignore", RuntimeWarning)
            self.assertEqual(main(["--output-dir", str(output), "--auth", "azure-cli"]), 0)
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["splits"]["train"]["tokens"], 8)
        self.assertEqual(report["splits"]["validation"]["tokens"], 8)
        self.assertEqual(len(report["benchmarks"]), 2)
        self.assertFalse((output / "failure.json").exists())


if __name__ == "__main__":
    unittest.main()
