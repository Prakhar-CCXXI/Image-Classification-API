import requests
from PIL import Image
from io import BytesIO
import numpy as np
import tensorflow as tf


# External model API endpoint
MODEL_API_URL = "https://your-model-api/predict"


def read_image(image_bytes: bytes) -> Image.Image:
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def preprocess_image(image: Image.Image) -> bytes:
    """
    Convert image to bytes to send to external API
    """
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def predict(image_bytes: bytes) -> dict:
    """
    Send image to external model API
    """
    files = {
        "file": ("image.jpg", image_bytes, "image/jpeg")
    }

    response = requests.post(MODEL_API_URL, files=files, timeout=30)
    response.raise_for_status()

    return response.json()
