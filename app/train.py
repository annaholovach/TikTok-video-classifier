from pathlib import Path
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import json
from tqdm import tqdm
import evaluate
import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
from utils.data_transform import VideoDataset, transform
from model import download_model_from_mlflow
from collections import defaultdict
from minio_client import bucket, client_train
from dotenv import load_dotenv
import os

mode = os.getenv("MODE", "train")
env_file = f".env.{mode}"

load_dotenv(dotenv_path=env_file)

mlflow.set_experiment("Video-Classification")

video_map = defaultdict(list)

for obj in client_train.list_objects(bucket, prefix="Dataset", recursive=True):
    parts = Path(obj.object_name).parts  # ['Dataset', 'train', 'Safe', 'video1.mp4']

    if len(parts) == 4:
        _, split, class_name, _ = parts
        video_map[split].append((obj.object_name, class_name))

all_classes = sorted({cls for entries in video_map.values() for _, cls in entries})
label2id = {label: i for i, label in enumerate(all_classes)}
id2label = {i: label for label, i in label2id.items()}

batch_size = 256
train_loader = DataLoader(VideoDataset(video_map["train"], label2id, transform=transform), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(VideoDataset(video_map["val"], label2id, transform=transform), batch_size=batch_size, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_lstm, id2label = download_model_from_mlflow()
model_lstm.to(device)
optimizer = optim.Adam(model_lstm.parameters(), lr=1e-3)

accuracy_metric = evaluate.load("accuracy")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")
f1_metric = evaluate.load("f1")

epoh = 1

with mlflow.start_run():
    mlflow.log_param("epochs", epoh)
    mlflow.log_param("lr", 1e-3)
    mlflow.log_param("model", "ConvLSTMModel")
    mlflow.log_param("batch_size", batch_size)

    for epoch in range(epoh):
        model_lstm.train()
        train_loss = 0
        for batch in tqdm(train_loader, desc=f"Train Epoch {epoch+1}"):
            videos, labels = batch
            videos = videos.to(device)
            labels = labels.to(device)

            outputs = model_lstm(videos)
            loss = F.cross_entropy(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model_lstm.eval()
        val_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Val Epoch {epoch+1}"):
                videos, labels = batch
                videos = videos.to(device)
                labels = labels.to(device)

                outputs = model_lstm(videos)
                loss = F.cross_entropy(outputs, labels)
                val_loss += loss.item()

                preds = outputs.argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        accuracy = accuracy_metric.compute(predictions=all_preds, references=all_labels)["accuracy"]
        precision = precision_metric.compute(predictions=all_preds, references=all_labels, average="weighted")["precision"]
        recall = recall_metric.compute(predictions=all_preds, references=all_labels, average="weighted")["recall"]
        f1 = f1_metric.compute(predictions=all_preds, references=all_labels, average="weighted")["f1"]
        avg_val_loss = val_loss / len(val_loader)

        mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
        mlflow.log_metric("val_loss", avg_val_loss, step=epoch)
        mlflow.log_metric("accuracy", accuracy, step=epoch)
        mlflow.log_metric("precision", precision, step=epoch)
        mlflow.log_metric("recall", recall, step=epoch)
        mlflow.log_metric("f1", f1, step=epoch)

        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
              f"Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    mlflow.pytorch.log_model(model_lstm, "model")

    with open("id2label.json", "w") as f:
        json.dump(id2label, f)
    mlflow.log_artifact("id2label.json")

    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/model"

    model_name = "LSTM-Video-Classifier"
    registered_model_version = mlflow.register_model(model_uri, model_name)
    client = MlflowClient()

    challenger_version = registered_model_version.version

    client.transition_model_version_stage(
        name=model_name,
        version=challenger_version,
        stage="Staging"
    )

    prod_models = client.get_latest_versions(name=model_name, stages=["Production"])

    if not prod_models:
        client.transition_model_version_stage(
            name=model_name,
            version=challenger_version,
            stage="Production"
        )
        print(f"No production model found. Version {challenger_version} promoted to Production.")
    else:
        champion_version = prod_models[0].version
        champion_run_id = prod_models[0].run_id

        champion_run = client.get_run(champion_run_id)
        champion_metrics = champion_run.data.metrics
        champion_accuracy = champion_metrics.get("accuracy", 0)

        challenger_accuracy = accuracy

        if challenger_accuracy > champion_accuracy:
            client.transition_model_version_stage(
                name=model_name,
                version=champion_version,
                stage="Staging"
            )
            client.transition_model_version_stage(
                name=model_name,
                version=challenger_version,
                stage="Production"
            )
            print(f"Challenger (v{challenger_version}) outperformed Champion (v{champion_version}). Promoted to Production.")
        else:
            print(f"Challenger (v{challenger_version}) did NOT outperform Champion (v{champion_version}). No promotion performed.")

