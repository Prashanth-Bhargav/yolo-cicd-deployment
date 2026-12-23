from fastapi import FastAPI, UploadFile, File, HTTPException
from app.inference import ObjectDetection
from PIL import Image
import tempfile
import os

app = FastAPI(title="YOLO Object Detection API")

detector = ObjectDetection(model_path="yolov8n.pt")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are supported"
        )

    image = Image.open(file.file).convert("RGB")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp:
        image.save(temp.name)
        temp_path = temp.name

    try:
        detections = detector.predict(temp_path)
        return {"detections": detections}
    finally:
        os.remove(temp_path)
