from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import pyarrow.dataset as ds
except ImportError:
    ds = None


def scan_raw_batches(
    path: str | Path,
    columns: list[str] | None = None,
    batch_rows: int = 50_000,
) -> Iterator[pa.RecordBatch]:
    if ds is None:
        parquet_file = pq.ParquetFile(path)
        yield from parquet_file.iter_batches(batch_size=batch_rows, columns=columns)
        return

    dataset = ds.dataset(str(path), format="parquet")
    scanner = dataset.scanner(columns=columns, batch_size=batch_rows)
    yield from scanner.to_batches()


def count_rows(path: str | Path) -> int:
    if ds is None:
        return int(pq.ParquetFile(path).metadata.num_rows)

    dataset = ds.dataset(str(path), format="parquet")
    return int(dataset.count_rows())


def collect_columns_to_numpy(
    path: str | Path,
    columns: list[str],
    batch_rows: int = 50_000,
) -> dict[str, np.ndarray]:
    buffers = {column: [] for column in columns}
    for batch in scan_raw_batches(path=path, columns=columns, batch_rows=batch_rows):
        for column in columns:
            buffers[column].append(batch.column(column).to_numpy(zero_copy_only=False))

    result: dict[str, np.ndarray] = {}
    for column in columns:
        if buffers[column]:
            result[column] = np.concatenate(buffers[column], axis=0)
        else:
            result[column] = np.array([], dtype=np.int64)
    return result
