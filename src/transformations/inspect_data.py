from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "bronze" / "yellow_tripdata_2024-01.parquet"


def inspect_parquet() -> None:
    parquet_file = pq.ParquetFile(DATA_FILE)

    print("\n=== PARQUET METADATA ===")
    print(f"Number of rows: {parquet_file.metadata.num_rows}")
    print(f"Number of row groups: {parquet_file.metadata.num_row_groups}")
    print(f"Number of columns: {parquet_file.metadata.num_columns}")

    print("\n=== SCHEMA ===")
    print(parquet_file.schema)

    print("\n=== FIRST 5 ROWS ===")
    table = pq.read_table(DATA_FILE)
    print(table.slice(0, 5).to_pandas().to_string())


if __name__ == "__main__":
    inspect_parquet()