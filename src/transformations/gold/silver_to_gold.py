
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PROJECT_ROOT = Path(__file__).resolve().parents[3]

SILVER_PATH = PROJECT_ROOT / "data" / "silver" / "yellow_taxi"
GOLD_PATH = PROJECT_ROOT / "data" / "gold"


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .master("local[*]")
        .appName("DataFlow-Silver-to-Gold")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def inspect_date_range(df) -> None:
    print("\nInspecting pickup dates...")

    date_stats = df.agg(
        F.min("tpep_pickup_datetime").alias("min_pickup"),
        F.max("tpep_pickup_datetime").alias("max_pickup"),
    )

    date_stats.show(truncate=False)

    outside_january = df.filter(
        (
            F.col("tpep_pickup_datetime")
            < F.lit("2024-01-01").cast("timestamp")
        )
        | (
            F.col("tpep_pickup_datetime")
            >= F.lit("2024-02-01").cast("timestamp")
        )
    ).count()

    null_pickup_dates = df.filter(
        F.col("tpep_pickup_datetime").isNull()
    ).count()

    print(f"Records outside January 2024: {outside_january:,}")
    print(f"Records with NULL pickup date: {null_pickup_dates:,}")


def create_daily_trip_metrics(spark: SparkSession) -> None:
    print("\nReading Silver data...")

    df = spark.read.parquet(str(SILVER_PATH))

    silver_count = df.count()
    print(f"Silver records: {silver_count:,}")

    # Inspect the date range before applying any date filters.
    inspect_date_range(df)

    print("\nCreating daily trip metrics...")

    daily_metrics = (
        df
        .filter(
            (F.col("tpep_pickup_datetime") >= F.lit("2024-01-01").cast("timestamp"))
            & (F.col("tpep_pickup_datetime") < F.lit("2024-02-01").cast("timestamp"))
        )
        .withColumn(
            "pickup_date",
            F.to_date("tpep_pickup_datetime")
        )
        .groupBy("pickup_date")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(
                F.sum("total_amount"), 2
            ).alias("total_revenue"),
            F.round(
                F.avg("total_amount"), 2
            ).alias("average_fare"),
            F.round(
                F.avg("trip_distance"), 2
            ).alias("average_distance"),
            F.round(
                F.avg("trip_duration_minutes"), 2
            ).alias("average_duration_minutes"),
        )
        .orderBy("pickup_date")
    )

    output_path = GOLD_PATH / "daily_trip_metrics"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    daily_metrics.write.mode("overwrite").parquet(str(output_path))

    print(f"\nDaily metrics saved to: {output_path}")

    print("\nDaily metrics preview:")
    daily_metrics.show(10, truncate=False)

    print("\nGold transformation completed successfully!")



def create_payment_type_metrics(spark: SparkSession) -> None:
    print("\nCreating payment type metrics...")

    df = spark.read.parquet(str(SILVER_PATH))

    # Analyze January 2024 only.
    january_df = df.filter(
        (F.col("tpep_pickup_datetime") >= F.lit("2024-01-01").cast("timestamp"))
        & (F.col("tpep_pickup_datetime") < F.lit("2024-02-01").cast("timestamp"))
    )

    # Aggregate metrics by payment type.
    payment_metrics = (
        january_df
        .groupBy("payment_type")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(F.sum("total_amount"), 2).alias("total_revenue"),
            F.round(F.avg("total_amount"), 2).alias("average_fare"),
            F.round(F.avg("trip_distance"), 2).alias("average_distance"),
        )
    )

    # Calculate the total number of trips.
    total_trips = january_df.count()

    # Calculate percentage of trips for each payment type.
    payment_metrics = (
        payment_metrics
        .withColumn(
            "trip_percentage",
            F.round(
                F.col("total_trips") / F.lit(total_trips) * 100,
                2
            )
        )
        .orderBy(F.desc("total_trips"))
    )

    output_path = GOLD_PATH / "payment_type_metrics"

    payment_metrics.write.mode("overwrite").parquet(str(output_path))

    print(f"Payment metrics saved to: {output_path}")
    payment_metrics.show(truncate=False)


def create_hourly_trip_metrics(spark: SparkSession) -> None:
    print("\nCreating hourly trip metrics...")

    df = spark.read.parquet(str(SILVER_PATH))

    # Analyze January 2024 only.
    january_df = df.filter(
        (F.col("tpep_pickup_datetime") >= F.lit("2024-01-01").cast("timestamp"))
        & (F.col("tpep_pickup_datetime") < F.lit("2024-02-01").cast("timestamp"))
    )

    # Extract pickup hour and aggregate metrics.
    hourly_metrics = (
        january_df
        .withColumn(
            "pickup_hour",
            F.hour("tpep_pickup_datetime")
        )
        .groupBy("pickup_hour")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(F.sum("total_amount"), 2).alias("total_revenue"),
            F.round(F.avg("total_amount"), 2).alias("average_fare"),
            F.round(F.avg("trip_distance"), 2).alias("average_distance"),
            F.round(
                F.avg("trip_duration_minutes"), 2
            ).alias("average_duration_minutes"),
        )
        .orderBy("pickup_hour")
    )

    output_path = GOLD_PATH / "hourly_trip_metrics"

    hourly_metrics.write.mode("overwrite").parquet(str(output_path))

    print(f"Hourly metrics saved to: {output_path}")
    hourly_metrics.show(24, truncate=False)


if __name__ == "__main__":
    spark = create_spark_session()

    try:
        create_daily_trip_metrics(spark)
        create_payment_type_metrics(spark)
        create_hourly_trip_metrics(spark)
    finally:
        spark.stop()
