from pathlib import Path

import cv2
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


def widget(widgets, label):
    return next(item for item in widgets if item.label == label)


@pytest.fixture
def app():
    st.cache_resource.clear()
    page = AppTest.from_file(APP, default_timeout=20).run()
    assert not page.exception
    yield page
    st.cache_resource.clear()


def open_upload(app, page):
    widget(app.sidebar.radio, "Page").set_value(page).run()
    widget(app.selectbox, "Image source").set_value("Upload an image").run()
    assert not app.exception


def upload_dark_image(app):
    y, x = np.indices((128, 128))
    gray = np.where((x // 8 + y // 8) % 2, 15, 45).astype(np.uint8)
    success, png = cv2.imencode(".png", gray)
    assert success
    app.file_uploader[0].set_value(("dark.png", png.tobytes(), "image/png")).run()
    assert not app.exception


def test_home_offers_image_and_video_pages_without_loading_a_detector(monkeypatch):
    from core import detector

    def unexpected_load(*args, **kwargs):
        pytest.fail("Opening Home should not load trained weights")

    monkeypatch.setattr(detector, "ObjectDetector", unexpected_load)
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    navigation = widget(app.sidebar.radio, "Page")
    assert navigation.value == "Home"
    assert navigation.options == ["Home", "Image Detection", "Image Enhancement", "Video Detection", "Live Webcam",
                                  "Model Performance", "About Project"]
    widget(app.button, "Open image enhancement").click().run()
    assert not app.exception
    assert widget(app.sidebar.radio, "Page").value == "Image Enhancement"


def test_detection_compares_upload_with_identical_settings(app, monkeypatch):
    from core import detector

    calls = []

    class FakeDetector:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.device = "cpu"

        def detect(self, image, confidence, iou):
            calls.append((self.model_name, confidence, iou, image.mean()))
            detections = (
                [{"class": "car", "confidence": 0.9, "bbox": [3, 4, 20, 30]}]
                if image.mean() > 50 else []
            )
            return {
                "annotated_image": image.copy(),
                "detections": detections,
                "counts": {"car": 1} if detections else {},
                "total_objects": len(detections),
                "inference_time_ms": 7.5,
                "device": self.device,
            }

    monkeypatch.setattr(detector, "ObjectDetector", FakeDetector)
    open_upload(app, "Image Detection")
    upload_dark_image(app)
    widget(app.selectbox, "Model").select("YOLOv8s")
    widget(app.slider, "Confidence threshold").set_value(0.4)
    widget(app.slider, "IoU threshold").set_value(0.55)
    widget(app.button, "Run detection").click().run()

    assert not app.exception
    assert len(calls) == 2
    assert [call[:3] for call in calls] == [("YOLOv8s", 0.4, 0.55)] * 2
    assert calls[1][3] > calls[0][3]
    assert len(app.image) >= 4
    car = app.dataframe[0].value.set_index("Class").loc["car"]
    assert (car["Original count"], car["Enhanced count"], car["Count change"]) == (0, 1, 1)
    assert car["Original mean confidence"] == "—"
    assert car["Enhanced mean confidence"] == "90.0%"
    assert {button.label for button in app.download_button} == {
        "Download original detections", "Download enhanced detections"
    }
    assert all(button.proto.url for button in app.download_button)

    widget(app.slider, "Confidence threshold").set_value(0.6).run()
    assert not app.exception
    assert not app.download_button
    assert len(calls) == 2


def test_manual_enhancement_offers_comparison_and_download(app):
    open_upload(app, "Image Enhancement")
    upload_dark_image(app)
    widget(app.radio, "Enhancement mode").set_value("Manual").run()
    methods = widget(app.multiselect, "Enhancement methods")
    methods.select("gamma")
    widget(app.button, "Apply enhancement").click().run()
    assert not app.exception
    assert not app.error
    assert len(app.image) >= 2
    assert len(app.download_button) == 1
    assert app.download_button[0].label == "Download enhanced image"
    assert app.download_button[0].proto.url
    brightness = app.table[0].value.set_index("Measurement").loc["Brightness"]
    assert brightness["After"] > brightness["Before"]
    assert any("Gamma correction" in item.value for item in app.caption)


def test_corrupt_upload_is_reported_without_detection(app):
    open_upload(app, "Image Detection")
    app.file_uploader[0].set_value(("corrupt.png", b"invalid", "image/png")).run()
    assert not app.exception
    assert app.error
    assert not app.download_button
