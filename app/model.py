import json
from mlflow.tracking import MlflowClient
import mlflow
import tempfile
import torch.nn as nn

def download_label_map(model_name="LSTM-Video-Classifier", stage="Production", artifact_path="id2label.json"):
    client = MlflowClient()
    
    versions = client.get_latest_versions(name=model_name, stages=[stage])
    if not versions:
        raise Exception(f"No model found in stage '{stage}'")

    model_version = versions[0]
    run_id = model_version.run_id

    with tempfile.TemporaryDirectory() as tmp_dir:
        local_path = client.download_artifacts(run_id, artifact_path, tmp_dir)
        with open(local_path, "r") as f:
            id2label = json.load(f)

    return id2label

def download_model_from_mlflow():
    model = mlflow.pytorch.load_model("models:/LSTM-Video-Classifier/Production")
    id2label = download_label_map()
    return model, id2label

class ConvLSTMModel(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=32, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(input_dim, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(32*16*16, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):  # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        x = x.view(B * T, C, H, W)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(B, T, -1)
        x = self.dropout(x)
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out


# def download_model():
#     model_file_path = "/tmp/conv_lstm_model_weights.pth"
#     id2label_file_path = "/tmp/id2label.json"

#     client.fget_object("models", "conv_lstm_model_weights.pth", model_file_path)
#     client.fget_object("models", "id2label.json", id2label_file_path)

#     model = ConvLSTMModel()

#     model.load_state_dict(torch.load(model_file_path, map_location=torch.device("cpu")))

#     model.eval()

#     with open(id2label_file_path, "r") as f:
#         id2label = json.load(f)

#     return model, id2label

# def download_weight():
#     model_file_path = "/tmp/conv_lstm_model_weights.pth"
#     id2label_file_path = "/tmp/id2label.json"

#     client_train.fget_object("models", "conv_lstm_model_weights.pth", model_file_path)
#     client_train.fget_object("models", "id2label.json", id2label_file_path)

#     model = ConvLSTMModel()

#     model.load_state_dict(torch.load(model_file_path, map_location=torch.device("cpu")))

#     return model



