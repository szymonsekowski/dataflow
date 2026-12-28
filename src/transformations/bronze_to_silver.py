from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRONZE_PATH = (
    PROJECT_ROOT
    / "data"
    / "bronze"
    / "yellow_tripdata_2024-01.parquet"
)

SILVER_PATH = PROJECT_ROOT / "data" / "silver" / "yellow_taxi"
QUARANTINE_PATH = PROJECT_ROOT / "data" / "quarantine" / "yellow_taxi"


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .master("local[*]")
        .appName("DataFlow-Bronze-to-Silver")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.hadoop.fs.permissions.umask-mode", "000")
        .getOrCreate()
    )


def transform_data(spark: SparkSession) -> None:
    print("Reading Bronze data...")

    df = spark.read.parquet(str(BRONZE_PATH))

    print(f"Bronze records: {df.count():,}")

    # Calculate trip duration in minutes.
    df = df.withColumn(
        "trip_duration_minutes",
        (
            F.unix_timestamp("tpep_dropoff_datetime")
            - F.unix_timestamp("tpep_pickup_datetime")
        ) / 60
    )

    # Add data quality flags.
    df = (
        df
        .withColumn(
            "is_zero_distance",
            F.col("trip_distance") <= 0
        )
        .withColumn(
            "is_negative_amount",
            F.col("total_amount") < 0
        )
        .withColumn(
            "is_disputed_payment",
            F.col("payment_type") == 4
        )
    )

    # Separate records with invalid timestamps.
    invalid_timestamps = (
        F.col("tpep_pickup_datetime").isNull()
        | F.col("tpep_dropoff_datetime").isNull()
        | (
            F.col("tpep_dropoff_datetime")
            < F.col("tpep_pickup_datetime")
        )
    )

    quarantine_df = df.filter(invalid_timestamps)
    silver_df = df.filter(~invalid_timestamps)

    # Remove exact duplicate rows.
    silver_df = silver_df.dropDuplicates()

    print(f"Silver records: {silver_df.count():,}")
    print(f"Quarantined records: {quarantine_df.count():,}")

    # Write output.
    silver_df.write.mode("overwrite").parquet(str(SILVER_PATH))

    quarantine_df.write.mode("overwrite").parquet(
        str(QUARANTINE_PATH)
    )

    print("Bronze to Silver transformation completed!")


def main() -> None:
    spark = create_spark_session()

    try:
        transform_data(spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()