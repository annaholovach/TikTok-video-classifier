import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import imageio
import tempfile
import os
from minio_client import client_train, bucket

class VideoDataset(Dataset):
    def __init__(self, video_paths, label2id, clip_len=16, transform=None):
        self.video_paths = video_paths
        self.label2id = label2id
        self.clip_len = clip_len
        self.transform = transform

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path, label_name = self.video_paths[idx] 
        label = self.label2id[label_name]

        frames = self._load_video_frames(video_path)
        if self.transform:
            frames = [self.transform(frame) for frame in frames]

        video_tensor = torch.stack(frames)  # (T, C, H, W)
        return video_tensor, label

    def _load_video_frames(self, path):
        video_data = client_train.get_object(bucket, path)
        video_bytes = video_data.read()

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_file.write(video_bytes)
            tmp_path = tmp_file.name

        try:
            reader = imageio.get_reader(tmp_path, 'ffmpeg')
            frames = []
            for i, frame in enumerate(reader):
                if i >= self.clip_len:
                    break
                image = Image.fromarray(frame)
                frames.append(image)
            reader.close()
        finally:
            os.remove(tmp_path)

        if len(frames) < self.clip_len:
            if not frames:
                raise ValueError(f"No frames extracted from video {path}")
            while len(frames) < self.clip_len:
                frames.append(frames[-1])

        return frames


transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])