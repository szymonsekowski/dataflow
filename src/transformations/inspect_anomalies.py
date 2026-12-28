from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "bronze" / "yellow_tripdata_2024-01.parquet"


def inspect_anomalies() -> None:
    table = pq.read_table(DATA_FILE)

    columns = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "total_amount",
        "payment_type",
    ]

    zero_distance = pc.fill_null(
        pc.less_equal(table["trip_distance"], 0),
        False,
    )

    negative_amount = pc.fill_null(
        pc.less(table["total_amount"], 0),
        False,
    )

    print("\n=== ZERO OR NEGATIVE DISTANCE ===")
    print(
        table.filter(zero_distance)
        .select(columns)
        .slice(0, 10)
        .to_pandas()
        .to_string(index=False)
    )

    print("\n=== NEGATIVE TOTAL AMOUNT ===")
    print(
        table.filter(negative_amount)
        .select(columns)
        .slice(0, 10)
        .to_pandas()
        .to_string(index=False)
    )


if __name__ == "__main__":
    inspect_anomalies()