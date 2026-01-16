FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app

COPY app ./app

RUN pip install -r ./app/requirements.txt

WORKDIR /app/app

CMD ["python", "train.py"]