from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import kagglehub
import os
from minio import Minio

MINIO_ENDPOINT = 'minio:9000'  # ім'я сервісу у docker-compose
MINIO_ACCESS_KEY = 'minioadmin'
MINIO_SECRET_KEY = 'minioadmin'
MINIO_BUCKET = 'datasets'

def download_and_upload():
    path = kagglehub.dataset_download("anhoangvo/tikharm-dataset")
    print("Path to dataset files:", path)
    
    client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False
    )
    
    found = client.bucket_exists(MINIO_BUCKET)
    if not found:
        client.make_bucket(MINIO_BUCKET)
    
    for root, dirs, files in os.walk(path):
        for filename in files:
            file_path = os.path.join(root, filename)
            object_name = os.path.relpath(file_path, path)
            print(f"Uploading {file_path} as {object_name} to bucket {MINIO_BUCKET}")
            client.fput_object(
                MINIO_BUCKET,
                object_name,
                file_path
            )

default_args = {
    'start_date': datetime(2025, 1, 1),
    'retries': 1,
}

with DAG('download_kaggle_and_upload_to_minio', schedule_interval=None, default_args=default_args, catchup=False) as dag:
    task = PythonOperator(
        task_id='download_and_upload',
        python_callable=download_and_upload
    )
