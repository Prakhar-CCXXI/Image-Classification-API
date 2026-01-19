
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from fastapi import FastAPI, File, UploadFile, HTTPException
from app.predictions import predict

app = FastAPI(
    title="Image Classification API",
    description="Upload an image and get classification results",
    version="1.0"
)

@app.get("/")
def health_check():
    return {"status": "API is running"}

@app.post("/predict")
async def classify_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File is not an image")

    image_bytes = await file.read()

    try:
        predictions = predict(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "filename": file.filename,
        "predictions": [
            {
                "label": label,
                "class": desc,
                "confidence": float(score)
            }
            for label, desc, score in predictions
        ]
    }
