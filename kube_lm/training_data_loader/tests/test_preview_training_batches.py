from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training_data_loader.entities.token_sources import TokenizerIdentity
from training_data_loader.handlers.preview_training_batches import main


class BatchPreviewTests(unittest.TestCase):
    def test_preview_uses_overrides_and_prints_shapes_not_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.jsonl"
            path.write_bytes(b"[10,20,30,40,50]\n")
            output = StringIO()
            with (
                patch(
                    "training_data_loader.handlers.create_training_data_loader.load_tokenizer_identity",
                    return_value=TokenizerIdentity("fixture", "fixture", frozenset(range(100))),
                ),
                redirect_stdout(output),
            ):
                code = main([
                    "--local", str(path), "--split", "train",
                    "--context-length", "3", "--batch-size", "2", "--batches", "1",
                    "--sequence-mode", "document",
                ])
            self.assertEqual(code, 0)
            self.assertIn("inputs=(2, 3), targets=(2, 3)", output.getvalue())
            self.assertIn("valid_targets=4", output.getvalue())
            self.assertNotIn("[10, 20, 30", output.getvalue())

    def test_invalid_cli_configuration_exits_with_an_explicit_error(self):
        output = StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit) as caught:
            main(["--local", "unused.jsonl", "--split", "train", "--context-length", "0"])
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("context_length must be a positive integer", output.getvalue())


if __name__ == "__main__":
    unittest.main()
