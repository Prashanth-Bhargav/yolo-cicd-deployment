
import torch
import pytest
from unittest.mock import MagicMock, patch
from app.inference import ObjectDetection


@patch("app.inference.YOLO")
def test_model_initialization(mock_yolo):

    detector = ObjectDetection("yolov8n.pt")

    mock_yolo.assert_called_once_with("yolov8n.pt")


@patch("app.inference.YOLO")
def test_prediction(mock_yolo):

    mock_model = mock_yolo.return_value

    mock_box = MagicMock()
    mock_box.cls = torch.tensor([0])
    mock_box.conf = torch.tensor([0.95])
    mock_box.xyxy = torch.tensor([[10, 20, 100, 150]])

    mock_result = MagicMock()
    mock_result.boxes = [mock_box]

    mock_model.predict.return_value = [mock_result]
    mock_model.names = {0: "person"}

    detector = ObjectDetection("yolov8n.pt")

    detections = detector.predict("test.jpg")

    assert len(detections) == 1
    assert detections[0]["class_id"] == 0
    assert detections[0]["class_name"] == "person"
    assert detections[0]["confidence"] == pytest.approx(0.95)
    assert detections[0]["bbox"] == [10, 20, 100, 150]


@patch("app.inference.YOLO")
def test_multiple_detections(mock_yolo):

    mock_model = mock_yolo.return_value

    # Create three mock bounding boxes
    boxes = []

    for class_id, confidence, bbox in [
        (0, 0.95, [10, 20, 100, 150]),
        (2, 0.89, [120, 30, 250, 180]),
        (16, 0.92, [300, 50, 400, 200])
    ]:
        box = MagicMock()
        box.cls = torch.tensor([class_id])
        box.conf = torch.tensor([confidence])
        box.xyxy = torch.tensor([bbox])
        boxes.append(box)

    # Mock YOLO result
    mock_result = MagicMock()
    mock_result.boxes = boxes

    mock_model.predict.return_value = [mock_result]
    mock_model.names = {
        0: "person",
        2: "car",
        16: "dog"
    }

    detector = ObjectDetection("yolov8n.pt")

    detections = detector.predict("test.jpg")

    assert len(detections) == 3

    assert [d["class_name"] for d in detections] == [
        "person", "car", "dog"
    ]


@patch("app.inference.YOLO")
def test_empty_predictions(mock_yolo):

    mock_model = mock_yolo.return_value

    # Simulate no detected objects
    mock_result = MagicMock()
    mock_result.boxes = []

    mock_model.predict.return_value = [mock_result]

    detector = ObjectDetection("yolov8n.pt")

    detections = detector.predict("empty.jpg")

    assert detections == []
