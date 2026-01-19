from PIL import Image
from io import BytesIO
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

# Model input size
INPUT_SHAPE = (224, 224)

# Load model once (IMPORTANT)
model = MobileNetV2(
    weights="imagenet",
    input_shape=(*INPUT_SHAPE, 3)
)

def read_image(image_bytes: bytes) -> Image.Image:
    """Read image bytes and convert to RGB"""
    return Image.open(BytesIO(image_bytes)).convert("RGB")

def preprocess_image(img: Image.Image) -> np.ndarray:
    """Preprocess image for MobileNetV2"""
    img = img.resize(INPUT_SHAPE)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    return preprocess_input(img_array)

def predict(image_bytes: bytes):
    """Run inference and return top-3 predictions"""
    img = read_image(image_bytes)
    processed = preprocess_image(img)
    preds = model.predict(processed)
    return decode_predictions(preds, top=3)[0]
