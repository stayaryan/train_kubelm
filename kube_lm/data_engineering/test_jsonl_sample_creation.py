import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from read_text_from_fineweb_parquet import iter_fineweb
from read_english_docs_from_kubernetes_zip import iter_kubernetes
from convert_kubernetes_markdown_to_text import CleaningError, clean_markdown
from create_pretraining_jsonl_samples import parse_args, run
from normalize_deduplicate_and_split_text import Document, SampleStats, collect_sample
from sources import InspectionError


class JsonlSampleCreationTests(unittest.TestCase):
    def test_markdown_preserves_code_and_renders_prose_templates(self):
        code = '```yaml\n# keep this comment\nvalue: "{{ literal }}"\n\nkind: Pod\n```\n'
        raw = (
            '---\ntitle: Pods\nweight: 5\n---\n'
            '<!-- overview -->\nA {{< glossary_tooltip text="Pod" term_id="pod" >}}.\n'
            '{{< note >}}Useful note.{{< /note >}}\n'
            '{{< feature-state for_k8s_version="v1.25" state="stable" >}}\n' + code
        )
        text, title = clean_markdown(raw, None)
        self.assertEqual(title, "Pods")
        self.assertTrue(text.startswith("# Pods\n"))
        self.assertIn("A Pod.", text)
        self.assertIn("Note:", text)
        self.assertIn("Feature state: v1.25 stable.", text)
        self.assertIn(code.rstrip(), text)
        self.assertNotIn("weight:", text)
        self.assertNotIn("<!-- overview -->", text)

    def test_unknown_templates_and_broken_documents_are_not_silently_removed(self):
        for raw in (
            "{{< unsupported >}}",
            "---\ntitle: missing closing separator",
            "```yaml\nkind: Pod",
            "<table><tr><td>value</td></tr></table>",
            "{{ .UnresolvedVariable }}",
        ):
            with self.subTest(raw=raw), self.assertRaises(CleaningError):
                clean_markdown(raw, None)

    def test_glossary_expansion_heading_and_recursion_limit(self):
        definitions = {
            "pod": ("Pod", "A group of containers.\n\nAdditional details."),
            "loop": ("Loop", '{{< glossary_definition term_id="loop" length="all" >}}'),
        }
        raw = (
            '{{< glossary_tooltip term_id="pod" >}}\n\n'
            '{{< glossary_definition term_id="pod" length="short" prepend="This is">}}\n\n'
            '{{% heading "whatsnext" %}}\n'
        )
        text, _ = clean_markdown(raw, None, definitions.__getitem__)
        self.assertIn("This is a group of containers.", text)
        self.assertNotIn("Additional details.", text)
        self.assertIn("## What's next", text)
        with self.assertRaisesRegex(CleaningError, "recursion_limit"):
            clean_markdown(definitions["loop"][1], None, definitions.__getitem__)

    def make_zip(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("website/content/en/docs/_index.md", "---\ntitle: Docs\n---\n")
            archive.writestr(
                "website/content/en/docs/pods.md",
                '---\ntitle: Pods\n---\nCreate a Pod using this configuration.\n'
                '{{< code file="pods/pod.yaml" >}}\n',
            )
            archive.writestr("website/content/en/examples/pods/pod.yaml",
                             "apiVersion: v1\nkind: Pod\n")
            archive.writestr("website/content/fr/docs/pods.md", "Not English")
            archive.writestr("website/content/en/docs/image.png", b"\x00")
            archive.writestr("website/content/en/examples/unreferenced.yaml", "Not included")
            archive.writestr("website/content/en/docs/unsupported.md", "{{< unknown >}}")
        output.seek(0)
        return output

    def test_english_selection_and_referenced_yaml_are_kept_together(self):
        documents = list(iter_kubernetes(self.make_zip(), 100, 1024 * 1024))
        self.assertEqual(len(documents), 3)
        stats = SampleStats()
        records = collect_sample(documents, "kubernetes-docs", 5, 10, stats)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIn("```yaml\napiVersion: v1\nkind: Pod\n```", record["text"])
        self.assertEqual(record["metadata"]["examples"],
                         ["website/content/en/examples/pods/pod.yaml"])
        self.assertEqual(record["metadata"]["url"], "https://kubernetes.io/docs/pods/")
        self.assertNotIn("unreferenced", record["text"])
        self.assertEqual(stats.reasons["empty_or_short"], 1)
        self.assertEqual(stats.reasons["unsupported_shortcode:unknown"], 1)

    def test_missing_example_is_an_explicit_filter_reason(self):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as archive:
            archive.writestr("content/en/docs/pods.md", '{{< code file="missing.yaml" >}}')
        output.seek(0)
        document = list(iter_kubernetes(output, 10, 1024))[0]
        self.assertEqual(document.skip_reason, "missing_example:missing.yaml")

    def test_normalization_deduplication_and_split_are_repeatable(self):
        docs = [
            Document("  First document\r\nsecond line  ", {"id": "a"}),
            Document("First document\nsecond line", {"id": "b"}),
            Document(None, {"id": "empty"}),
            Document("Different document", {"id": "c"}),
        ]
        stats = SampleStats()
        records = collect_sample(docs, "fineweb-edu", 5, 5, stats)
        repeated = collect_sample(reversed(docs), "fineweb-edu", 5, 5, SampleStats())
        self.assertEqual({r["id"]: r["split"] for r in records},
                         {r["id"]: r["split"] for r in repeated})
        other_source = collect_sample(docs, "kubernetes-docs", 5, 5, SampleStats())
        self.assertEqual([r["split"] for r in records], [r["split"] for r in other_source])
        self.assertEqual(stats.duplicate, 1)
        self.assertEqual(stats.filtered, 1)
        self.assertEqual(stats.read, stats.kept + stats.filtered + stats.duplicate)

    def test_fineweb_retains_real_metadata_and_enforces_scan_limit(self):
        output = io.BytesIO()
        pq.write_table(pa.table({"text": ["First text", "Second text", "Third text"],
                                 "id": ["a", "b", "c"], "score": [3.0, 4.0, 5.0]}), output)
        output.seek(0)
        documents = list(iter_fineweb(output, 2, 1024))
        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].metadata, {"id": "a", "score": 3.0})
        self.assertEqual(documents[0].text, "First text")

    def test_missing_parquet_text_column_fails(self):
        output = io.BytesIO()
        pq.write_table(pa.table({"wrong": ["text"]}), output)
        output.seek(0)
        with self.assertRaisesRegex(InspectionError, "text column"):
            list(iter_fineweb(output, 2, 1024))

    def test_local_sample_jsonl_manifest_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "website.zip"
            raw.write_bytes(self.make_zip().getvalue())
            original_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
            args = parse_args([
                "--source", "kubernetes", "--local", str(raw), "--output-dir",
                str(root / "output"), "--limit", "1", "--min-chars", "10",
            ])
            destination, manifest = run(args)
            self.assertTrue(destination.name.startswith("processed-"))
            data = destination.read_bytes()
            self.assertTrue(data.endswith(b"\n"))
            records = [json.loads(line) for line in data.splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(set(records[0]), {"id", "source", "text", "split", "metadata"})
            self.assertEqual(manifest["output"]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(json.loads((destination.parent / "manifest.json").read_text()),
                             manifest)
            with self.assertRaisesRegex(InspectionError, "already exists"):
                run(args)
            self.assertEqual(hashlib.sha256(raw.read_bytes()).hexdigest(), original_hash)

    def test_sample_limit_does_not_consume_extra_documents(self):
        def documents():
            yield Document("One usable document", {})
            raise AssertionError("Reader consumed past the requested sample")

        result = collect_sample(documents(), "fineweb-edu", 1, 5, SampleStats())
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
