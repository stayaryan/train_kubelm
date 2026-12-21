from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import tiktoken

from byte_pair_encoding.convert_pretraining_jsonl_to_token_ids import main
from byte_pair_encoding.encode_text_with_tiktoken import encode_text_with_tiktoken
from byte_pair_encoding.read_text_from_pretraining_jsonl import open_pretraining_jsonl_text
from byte_pair_encoding.write_document_token_ids import write_document_token_ids


class EncodeAndWriteTests(unittest.TestCase):
    def test_preserves_document_boundaries_and_treats_special_marker_as_text(self):
        encoding = tiktoken.Encoding(
            name="test-bytes",
            pat_str=r"(?s).+",
            mergeable_ranks={bytes([value]): value for value in range(256)},
            special_tokens={"<|end|>": 256},
        )
        texts = ["  kubectl\n\tC:\\pods\\caf\u00e9  ", "literal <|end|>"]
        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "tokens-sample.jsonl"
            source.write_text(
                "".join(json.dumps({"split": "train", "text": text}) + "\n" for text in texts),
                encoding="utf-8",
            )
            with patch("tiktoken.get_encoding", return_value=encoding) as load:
                with open_pretraining_jsonl_text(
                    local_path=source, expected_split="train", read_budget_bytes=1024,
                ) as documents:
                    write_document_token_ids(
                        encode_text_with_tiktoken(documents, encoding_name="test-bytes"), output,
                    )
            load.assert_called_once_with("test-bytes")
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records, [list(text.encode("utf-8")) for text in texts])
            self.assertEqual([encoding.decode(ids) for ids in records], texts)

    def test_failed_stream_removes_partial_sample(self):
        def documents():
            yield [1, 2]
            raise ValueError("source failed")

        with TemporaryDirectory() as directory:
            output = Path(directory) / "tokens-sample.jsonl"
            with self.assertRaisesRegex(ValueError, "source failed"):
                write_document_token_ids(documents(), output)
            self.assertFalse(output.exists())

    def test_writer_does_not_overwrite_existing_file(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "tokens-sample.jsonl"
            output.write_bytes(b"[99]\n")
            with self.assertRaises(FileExistsError):
                write_document_token_ids(iter([[1, 2]]), output)
            self.assertEqual(output.read_bytes(), b"[99]\n")

    def test_converter_stops_at_the_token_cap_before_parsing_another_record(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_bytes(
                b'{"split":"train","text":"ab"}\n'
                b'{"split":"train","text":"cdef"}\n'
                b'not JSON\n'
            )
            output = root / "run"
            args = [
                "--local", str(source), "--split", "train", "--encoding", "test",
                "--max-tokens", "4", "--output-dir", str(output),
            ]
            with patch("tiktoken.get_encoding") as load, redirect_stdout(StringIO()):
                load.return_value.encode_ordinary.side_effect = lambda text: list(text.encode())
                self.assertEqual(main(args), 0)
            self.assertEqual((output / "token-ids-sample.jsonl").read_bytes(), b"[97,98]\n[99,100]\n")
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["tokens_written"], 4)
            self.assertEqual(manifest["documents_written"], 2)
            self.assertTrue(manifest["last_document_truncated"])

    def test_converter_does_not_mark_a_failed_sample_complete(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_bytes(b'{"split":"train","text":"ab"}\nnot JSON\n')
            output = root / "run"
            with patch("tiktoken.get_encoding") as load, redirect_stderr(StringIO()) as errors:
                load.return_value.encode_ordinary.return_value = [97, 98]
                with self.assertRaises(SystemExit) as raised:
                    main([
                        "--local", str(source), "--split", "train", "--encoding", "test",
                        "--max-tokens", "4", "--output-dir", str(output),
                    ])
            self.assertEqual(raised.exception.code, 1)
            self.assertIn("line 2: invalid JSON", errors.getvalue())
            self.assertFalse((output / "manifest.json").exists())
            self.assertFalse((output / "token-ids-sample.jsonl").exists())
