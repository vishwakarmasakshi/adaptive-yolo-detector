from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from config.settings import DATA_DIR, MODEL_PATHS
from core import detector as module


@pytest.fixture
def model_setup(tmp_path, monkeypatch):
    weights = tmp_path / "model.pt"
    weights.touch()
    monkeypatch.setattr(module, "MODEL_PATHS", {"demo": weights})
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    model = Mock()
    loader = Mock(return_value=model)
    monkeypatch.setattr(module, "YOLO", loader)
    return weights, loader, model


def test_validates_checkpoint_before_loading(model_setup):
    weights, loader, _ = model_setup
    with pytest.raises(ValueError, match="Unknown model"):
        module.ObjectDetector("unknown")
    weights.unlink()
    with pytest.raises(FileNotFoundError, match="weights"):
        module.ObjectDetector("demo")
    loader.assert_not_called()


def test_cpu_retry_is_sticky_and_keeps_prediction_arguments(model_setup):
    weights, loader, model = model_setup
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    boxes = torch.tensor([[2, 1, 19, 15, 0.75, 1]])

    def predict(**kwargs):
        if kwargs["device"] == "mps":
            raise NotImplementedError("Operation is unavailable on the MPS backend")
        model.predictor = SimpleNamespace(device=torch.device("cpu"))
        return [Results(image, "test.png", {1: "car"}, boxes=boxes)]

    model.predict.side_effect = predict
    detector = module.ObjectDetector("demo", device="auto")
    first = detector.detect(image, confidence=0.4, iou=0.6)
    second = detector.detect(image, confidence=0.4, iou=0.6)
    loader.assert_called_once_with(str(weights))
    calls = [call.kwargs for call in model.predict.call_args_list]
    assert [call["device"] for call in calls] == ["mps", "cpu", "cpu"]
    assert all(call["conf"] == 0.4 and call["iou"] == 0.6 for call in calls)
    assert first["device"] == second["device"] == "cpu"
    assert first["counts"] == {"car": 1}
    assert first["total_objects"] == 1
    assert first["detections"] == [{"class": "car", "confidence": 0.75, "bbox": [2, 1, 19, 15]}]
    assert first["annotated_image"].shape == image.shape
    assert first["inference_time_ms"] >= 0


def test_unrelated_runtime_errors_propagate(model_setup):
    _, _, model = model_setup
    model.predict.side_effect = RuntimeError("Corrupt checkpoint")
    detector = module.ObjectDetector("demo", device="mps")
    with pytest.raises(RuntimeError, match="Corrupt checkpoint"):
        detector.detect(np.zeros((8, 8, 3), np.uint8))
    assert model.predict.call_count == 1


def test_skips_unavailable_mps_and_validates_thresholds(model_setup, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    detector = module.ObjectDetector("demo", device="auto")
    assert detector.device == "cpu"
    image = np.zeros((8, 8, 3), np.uint8)
    with pytest.raises(ValueError, match="Confidence"):
        detector.detect(image, confidence=-0.1)
    with pytest.raises(ValueError, match="IoU"):
        detector.detect(image, iou=float("nan"))
    with pytest.raises(ValueError, match="image"):
        detector.detect(None)
    detector.model.predict.assert_not_called()


@pytest.mark.parametrize("model_name", ["YOLOv8n", "YOLOv8s"])
def test_local_checkpoint_cpu_prediction(model_name):
    source = DATA_DIR / "images" / "sample.jpg"
    if not source.is_file() or not MODEL_PATHS[model_name].is_file():
        pytest.skip("Local model or sample is unavailable")
    detector = module.ObjectDetector(model_name, device="cpu")
    result = detector.detect_image(source)
    assert set(detector.model.names.values()) == {"person", "car", "truck", "motorcycle", "bus", "bike"}
    assert result["device"] == "cpu"
    assert result["annotated_image"].shape == cv2.imread(str(source)).shape
    assert detector.model.predictor.dataset is None
    assert detector.model.predictor.batch is None
    assert detector.model.predictor.results is None
    assert sum(result["counts"].values()) == len(result["detections"]) == result["total_objects"]
