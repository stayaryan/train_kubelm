"""Standardize line endings, remove repeated documents, and label train/validation."""

from collections import Counter
from dataclasses import dataclass, field
import hashlib


@dataclass
class Document:
    text: str | None
    metadata: dict
    skip_reason: str | None = None


@dataclass
class SampleStats:
    read: int = 0
    kept: int = 0
    filtered: int = 0
    duplicate: int = 0
    reasons: Counter = field(default_factory=Counter)
    issues: list = field(default_factory=list)

    def reject(self, reason, metadata):
        self.filtered += 1
        self.reasons[reason] += 1
        self.issues.append({
            "reason": reason,
            "document": metadata.get("path", metadata.get("id")),
        })

    def as_dict(self):
        return {
            "read": self.read, "kept": self.kept, "filtered": self.filtered,
            "duplicate": self.duplicate, "reasons": dict(self.reasons),
            "issues": self.issues,
        }


def normalize_text(text):
    return text.replace("\r\n", "\n").replace("\r", "\n").strip("\ufeff \t\n")


def prepare_record(document, source, min_chars):
    if document.skip_reason:
        return None, document.skip_reason
    text = normalize_text(document.text or "")
    if not text or len(text) < min_chars:
        return None, "empty_or_short"
    if "\x00" in text or "\ufffd" in text:
        return None, "invalid_text_characters"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "id": f"{source}:{digest}",
        "source": source,
        "text": text,
        "split": "validation" if int(digest[:16], 16) % 100 == 0 else "train",
        "metadata": document.metadata,
    }, None


def collect_sample(documents, source, limit, min_chars, stats):
    records = []
    seen = set()
    for document in documents:
        stats.read += 1
        record, reason = prepare_record(document, source, min_chars)
        if reason:
            stats.reject(reason, document.metadata)
            continue
        digest = record["id"].split(":", 1)[1]
        if digest in seen:
            stats.duplicate += 1
            continue
        seen.add(digest)
        records.append(record)
        stats.kept += 1
        if len(records) == limit:
            break
    return records
