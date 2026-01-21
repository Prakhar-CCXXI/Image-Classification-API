from fastapi import FastAPI, File, UploadFile
import uvicorn

from predictions import read_image, preprocess_image, predict

app = FastAPI()


@app.get("/index")
def hello_world(name: str):
    return {"message": f"Hello, {name}!"}


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)):
    image_bytes = await file.read()

    image = read_image(image_bytes)
    processed_image = preprocess_image(image)
    prediction = predict(processed_image)

    return prediction


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000
    )
