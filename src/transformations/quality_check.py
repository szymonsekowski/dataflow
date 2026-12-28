from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "bronze" / "yellow_tripdata_2024-01.parquet"


def count_true(mask: pa.Array) -> int:
    return pc.sum(pc.cast(mask, pa.int64())).as_py() or 0


def run_quality_checks() -> None:
    table = pq.read_table(DATA_FILE)

    total_rows = table.num_rows

    pickup = table["tpep_pickup_datetime"]
    dropoff = table["tpep_dropoff_datetime"]
    distance = table["trip_distance"]
    total_amount = table["total_amount"]

    missing_dates = pc.or_(
        pc.is_null(pickup),
        pc.is_null(dropoff),
    )

    invalid_duration = pc.fill_null(
        pc.less(dropoff, pickup),
        False,
    )

    invalid_distance = pc.fill_null(
        pc.less_equal(distance, 0),
        False,
    )

    negative_amount = pc.fill_null(
        pc.less(total_amount, 0),
        False,
    )

    print("\n=== DATA QUALITY REPORT ===")
    print(f"Total rows: {total_rows:,}")

    print("\n--- Missing values ---")
    for column in table.column_names:
        null_count = table[column].null_count
        if null_count > 0:
            print(f"{column}: {null_count:,}")

    print("\n--- Invalid records ---")
    print(f"Missing pickup/dropoff dates: {count_true(missing_dates):,}")
    print(f"Dropoff before pickup: {count_true(invalid_duration):,}")
    print(f"Distance <= 0: {count_true(invalid_distance):,}")
    print(f"Negative total amount: {count_true(negative_amount):,}")


if __name__ == "__main__":
    run_quality_checks()