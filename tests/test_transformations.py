
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def test_invalid_timestamps_are_identified(spark):
    data = [
        (datetime(2024, 1, 1, 10, 0), datetime(2024, 1, 1, 10, 30)),
        (datetime(2024, 1, 1, 11, 0), datetime(2024, 1, 1, 10, 30)),
        (None, datetime(2024, 1, 1, 12, 0)),
    ]

    df = spark.createDataFrame(
        data,
        ["pickup", "dropoff"]
    )

    invalid_timestamps = (
        F.col("pickup").isNull()
        | F.col("dropoff").isNull()
        | (F.col("dropoff") < F.col("pickup"))
    )

    valid_df = df.filter(~invalid_timestamps)
    quarantine_df = df.filter(invalid_timestamps)

    assert valid_df.count() == 1
    assert quarantine_df.count() == 2


def test_january_filter(spark):
    data = [
        (datetime(2024, 1, 1, 0, 0),),
        (datetime(2024, 1, 31, 23, 59),),
        (datetime(2024, 2, 1, 0, 0),),
        (datetime(2023, 12, 31, 23, 59),),
    ]

    df = spark.createDataFrame(data, ["pickup"])

    january_df = df.filter(
        (F.col("pickup") >= F.lit("2024-01-01").cast("timestamp"))
        & (F.col("pickup") < F.lit("2024-02-01").cast("timestamp"))
    )

    assert january_df.count() == 2



def test_daily_metrics_aggregation(spark):
    data = [
        (datetime(2024, 1, 1, 8, 0), 10.0),
        (datetime(2024, 1, 1, 9, 0), 20.0),
        (datetime(2024, 1, 2, 8, 0), 30.0),
    ]

    df = spark.createDataFrame(
        data,
        ["pickup", "total_amount"]
    )

    daily_metrics = (
        df
        .withColumn("pickup_date", F.to_date("pickup"))
        .groupBy("pickup_date")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(F.sum("total_amount"), 2).alias("total_revenue"),
            F.round(F.avg("total_amount"), 2).alias("average_fare"),
        )
    )

    results = {
        row["pickup_date"]: row
        for row in daily_metrics.collect()
    }

    january_first = results[datetime(2024, 1, 1).date()]

    assert january_first["total_trips"] == 2
    assert january_first["total_revenue"] == 30.0
    assert january_first["average_fare"] == 15.0



def test_payment_type_percentages(spark):
    data = [
        (1,),
        (1,),
        (1,),
        (2,),
        (2,),
    ]

    df = spark.createDataFrame(data, ["payment_type"])

    total_trips = df.count()

    metrics = (
        df
        .groupBy("payment_type")
        .agg(F.count("*").alias("total_trips"))
        .withColumn(
            "trip_percentage",
            F.round(
                F.col("total_trips") / F.lit(total_trips) * 100,
                2
            )
        )
    )

    results = {
        row["payment_type"]: row["trip_percentage"]
        for row in metrics.collect()
    }

    assert results[1] == 60.0
    assert results[2] == 40.0
    assert sum(results.values()) == 100.0
