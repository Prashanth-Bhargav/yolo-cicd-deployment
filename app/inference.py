from ultralytics import YOLO

class ObjectDetection:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def predict(self, image_path):
        results = self.model.predict(
            source=image_path,
            conf=0.25
        )

        detections = []
        for result in results:
            for box in result.boxes:
                detections.append({
                    "class_id": int(box.cls[0]),
                    "class_name": self.model.names[int(box.cls[0])],
                    "confidence": float(box.conf[0]),
                    "bbox": box.xyxy[0].tolist()
                })

        return detections