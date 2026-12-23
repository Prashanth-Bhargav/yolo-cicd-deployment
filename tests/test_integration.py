
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_actual_yolo_inference():

    with open("tests/images/test_image.jpg", "rb") as image:

        response = client.post(
            "/predict",
            files={
                "file": (
                    "test_image.jpg",
                    image,
                    "image/jpeg"
                )
            }
        )

    assert response.status_code == 200

    data = response.json()

    assert "detections" in data
    assert isinstance(data["detections"], list)

    for detection in data["detections"]:
        assert "class_id" in detection
        assert "class_name" in detection
        assert "confidence" in detection
        assert "bbox" in detection
