
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.ingestion.download_taxi_data import download_taxi_data
from src.transformations.bronze_to_silver import (
    create_spark_session as create_silver_spark,
    transform_data,
)
from src.transformations.gold.silver_to_gold import (
    create_spark_session as create_gold_spark,
    create_daily_trip_metrics,
    create_payment_type_metrics,
    create_hourly_trip_metrics,
)


def run_bronze_to_silver():
    spark = create_silver_spark()
    try:
        transform_data(spark)
    finally:
        spark.stop()


def run_silver_to_gold():
    spark = create_gold_spark()
    try:
        create_daily_trip_metrics(spark)
        create_payment_type_metrics(spark)
        create_hourly_trip_metrics(spark)
    finally:
        spark.stop()


with DAG(
    dag_id="dataflow_pipeline",
    description="NYC Taxi end-to-end data engineering pipeline",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["dataflow", "nyc-taxi", "pyspark"],
) as dag:

    ingest = PythonOperator(
        task_id="download_taxi_data",
        python_callable=lambda: str(download_taxi_data()),
    )

    silver = PythonOperator(
        task_id="bronze_to_silver",
        python_callable=run_bronze_to_silver,
    )

    gold = PythonOperator(
        task_id="silver_to_gold",
        python_callable=run_silver_to_gold,
    )

    ingest >> silver >> gold
