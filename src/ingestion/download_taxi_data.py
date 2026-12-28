from pathlib import Path

import requests


DATA_URL = (
    "https://d37ci6vzurychx.cloudfront.net/trip-data/"
    "yellow_tripdata_2024-01.parquet"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRONZE_DIR = PROJECT_ROOT / "data" / "bronze"


def download_taxi_data() -> Path:
    BRONZE_DIR.mkdir(parents=True, exist_ok=True)

    output_path = BRONZE_DIR / "yellow_tripdata_2024-01.parquet"

    if output_path.exists():
        print(f"File already exists: {output_path}")
        return output_path

    print("Downloading NYC Yellow Taxi data...")

    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()

    output_path.write_bytes(response.content)

    print(f"Download completed: {output_path}")
    print(f"File size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")

    return output_path


if __name__ == "__main__":
    download_taxi_data()