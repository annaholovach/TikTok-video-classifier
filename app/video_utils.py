from torchvision import transforms
from PIL import Image
import torch
import cv2

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

def load_video(video_path, clip_len=16):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while len(frames) < clip_len and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    while len(frames) < clip_len:
        frames.append(frames[-1])

    return frames[:clip_len]

def preprocess_frames(frames, transform=None):
    pil_frames = [Image.fromarray(frame) for frame in frames]
    if transform:
        pil_frames = [transform(frame) for frame in pil_frames]
    video_tensor = torch.stack(pil_frames)
    return video_tensor  # shape: (T, C, H, W)

def predict_on_video(model, video_path, transform, device, id2label, clip_len=16):
    frames = load_video(video_path, clip_len)
    video_tensor = preprocess_frames(frames, transform).to(device)
    model.eval()
    with torch.no_grad():
        output = model(video_tensor.unsqueeze(0))  # (1, T, C, H, W)
        _, predicted = torch.max(output, 1)
        return id2label[str(predicted.item())]
