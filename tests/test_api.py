
from fastapi.testclient import TestClient
from unittest.mock import patch
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_invalid_file_upload():
    response = client.post(
        "/predict",
        files={
            "file": ("test.txt", b"hello", "text/plain")
        }
    )

    assert response.status_code == 400


@patch("app.main.detector.predict")
def test_valid_image_upload(mock_predict):

    mock_predict.return_value = [
        {
            "class_id": 0,
            "class_name": "person",
            "confidence": 0.95,
            "bbox": [10, 20, 100, 150]
        }
    ]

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
    assert len(response.json()["detections"]) == 1
    assert response.json()["detections"][0]["class_name"] == "person"
