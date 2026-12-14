"""Read FineWeb records in batches, optionally stopping at a bounded prefix."""

import pyarrow as pa
import pyarrow.parquet as pq

from normalize_deduplicate_and_split_text import Document
from sources import InspectionError


METADATA_COLUMNS = (
    "id", "url", "dump", "file_path", "language", "language_score",
    "token_count", "score", "int_score",
)


def iter_fineweb(source, max_scan, max_document_bytes):
    parquet = pq.ParquetFile(source, pre_buffer=False)
    schema = parquet.schema_arrow
    if "text" not in schema.names:
        raise InspectionError("FineWeb schema is missing the required text column")
    if not (pa.types.is_string(schema.field("text").type)
            or pa.types.is_large_string(schema.field("text").type)):
        raise InspectionError("FineWeb text column must contain strings")
    columns = ["text"] + [name for name in METADATA_COLUMNS if name in schema.names]
    read = 0
    for batch in parquet.iter_batches(
            batch_size=32 if max_scan is None else min(32, max_scan),
            columns=columns, use_threads=False):
        for row in batch.to_pylist():
            metadata = {name: row[name] for name in columns if name != "text"}
            text = row["text"]
            reason = None
            if text is not None and len(text.encode("utf-8")) > max_document_bytes:
                reason = "document_exceeds_byte_limit"
            yield Document(text, metadata, reason)
            read += 1
            if max_scan is not None and read >= max_scan:
                return
