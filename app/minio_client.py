from minio import Minio

client = Minio(
    "minio:9000", 
    access_key="minioadmin",
    secret_key="minioadmin",
    secure=False
)

client_train = Minio(
    "host.docker.internal:9000", 
    access_key="minioadmin",
    secret_key="minioadmin",
    secure=False
)

bucket = "datasets"
