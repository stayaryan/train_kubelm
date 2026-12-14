"""Inspect Parquet schema, metadata counts, and a small record sample."""

from sources import InspectionError


def inspect_parquet(source, args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source, pre_buffer=False)
    schema = parquet.schema_arrow
    columns = args.columns
    if columns is None:
        columns = ["text"] if "text" in schema.names else [
            field.name for field in schema
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type)
        ][:1]
    missing = set(columns) - set(schema.names)
    if missing:
        raise InspectionError(f"Unknown Parquet columns: {sorted(missing)}")
    rows = []
    if columns:
        for batch in parquet.iter_batches(
                batch_size=args.samples, columns=columns, use_threads=False):
            # Convert only the requested sample, not the entire shard.
            rows = [
                {key: str(value)[:args.sample_bytes] if value is not None else None
                 for key, value in row.items()}
                for row in batch.to_pylist()
            ]
            break
    return {
        "format": "parquet",
        "row_count": parquet.metadata.num_rows,
        "row_group_count": parquet.metadata.num_row_groups,
        "schema": [{"name": field.name, "type": str(field.type),
                    "nullable": field.nullable} for field in schema],
        "sampled_columns": columns,
        "samples": rows,
        "scope": "Footer metadata and first record batch only; not a full quality scan",
        "sampling_note": "No string column found" if not columns else None,
    }
