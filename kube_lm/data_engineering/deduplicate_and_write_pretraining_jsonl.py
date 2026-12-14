"""Deduplicate full runs on disk and stream split JSONL plus exclusion reports."""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import sqlite3

from normalize_deduplicate_and_split_text import prepare_record
from sources import InspectionError


def json_line(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


class PretrainingJsonlWriter:
    def __init__(self, directory):
        self.directory = directory
        self.counts = {}
        self.outputs = []
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.database = sqlite3.connect(self.directory / "deduplication.sqlite3")
            self.stack.callback(self.database.close)
            self.database.execute("PRAGMA cache_size = -8192")
            self.database.execute("CREATE TABLE seen (digest TEXT PRIMARY KEY) WITHOUT ROWID")
            self.issues = self.stack.enter_context(
                (self.directory / "filtered-documents.jsonl").open("xb")
            )
            return self
        except Exception:
            self.stack.close()
            raise

    def __exit__(self, *exception):
        return self.stack.__exit__(*exception)

    def write_documents(self, documents, name, label, min_chars):
        counts = {
            "read": 0, "kept": 0, "filtered": 0, "duplicate": 0,
            "split_counts": {"train": 0, "validation": 0}, "reasons": Counter(),
        }
        self.counts[name] = counts
        with ExitStack() as files:
            outputs = {}
            for split in ("train", "validation"):
                path = self.directory / f"processed-{name}-{split}.jsonl"
                outputs[split] = (
                    files.enter_context(path.open("xb")), hashlib.sha256(), path,
                )
            for document in documents:
                counts["read"] += 1
                record, reason = prepare_record(document, label, min_chars)
                if reason:
                    counts["filtered"] += 1
                    # Full details are streamed separately; path-bearing reasons
                    # must not grow an in-memory dictionary for every document.
                    counts["reasons"][reason.split(":", 1)[0]] += 1
                    self.issues.write(json_line({
                        "source": name, "reason": reason,
                        "document": document.metadata.get("path", document.metadata.get("id")),
                    }))
                    continue
                digest = record["id"].split(":", 1)[1]
                inserted = self.database.execute(
                    "INSERT OR IGNORE INTO seen VALUES (?)", (digest,),
                ).rowcount
                if not inserted:
                    counts["duplicate"] += 1
                    continue
                output, checksum, _ = outputs[record["split"]]
                line = json_line(record)
                output.write(line)
                checksum.update(line)
                counts["kept"] += 1
                counts["split_counts"][record["split"]] += 1
                if counts["kept"] % 1024 == 0:
                    self.database.commit()
            self.database.commit()
        for split, (_, checksum, path) in outputs.items():
            self.outputs.append({
                "file": path.name, "size_bytes": path.stat().st_size,
                "sha256": checksum.hexdigest(),
                "records": counts["split_counts"][split],
            })
        if not counts["kept"] and not counts["duplicate"]:
            raise InspectionError(f"No usable documents in {name}; inspect filtered-documents.jsonl")
