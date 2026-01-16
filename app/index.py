from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from model import download_model_from_mlflow
from video_utils import predict_on_video, transform
import os
import traceback
from dotenv import load_dotenv

app = FastAPI()

mode = os.getenv("MODE", "base")  # "train" або "base"
env_file = f".env.{mode}"
load_dotenv(dotenv_path=env_file)
model, id2label = download_model_from_mlflow()

print(f'model downloaded successfully')

@app.post("/predict")
async def predict_video(file: UploadFile = File(...)):
    try:
        video_path = f"/tmp/{file.filename}"
        with open(video_path, "wb") as f:
            f.write(await file.read())

        predicted = predict_on_video(model, video_path, transform, 'cpu', id2label)
        os.remove(video_path) 
        return JSONResponse(content={"prediction": predicted})

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    
@app.get("/health")
def health_check():
    try:
        if model is not None and id2label is not None:
            return {"status": "ok", "message": "Model is loaded and ready"}
        else:
            return {"status": "error", "message": "Model or labels not loaded"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

