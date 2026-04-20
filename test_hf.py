import os
import sys
from huggingface_hub import InferenceClient
from PIL import Image
import numpy as np

token = ""
with open(".env", "r") as f:
    for line in f:
        if line.startswith("HF_TOKEN="):
            token = line.strip().split("=")[1]
            break

client = InferenceClient(provider="auto", api_key=token)
model_id = "nvidia/segformer-b5-finetuned-ade-640-640"
try:
    result_list = client.image_segmentation("dataset/images/satImage_001.png", model=model_id)
    for item in result_list:
        print(f"Label: {item.get('label')}")
except Exception as e:
    print(f"Error: {e}")
