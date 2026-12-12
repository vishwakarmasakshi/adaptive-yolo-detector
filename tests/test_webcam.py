from contextlib import contextmanager
from fractions import Fraction
from threading import Event, Thread

import av
import numpy as np
import pytest

from core.webcam import WebcamSession


def make_frame():
    y, x = np.indices((96, 128))
    pixels = np.where((x // 8 + y // 8) % 2, 10, 40).astype(np.uint8)
    frame = av.VideoFrame.from_ndarray(np.repeat(pixels[:, :, None], 3, axis=2), format="bgr24")
    frame.pts = 6000
    frame.time_base = Fraction(1, 90_000)
    return frame


class Detector:
    def __init__(self):
        self.calls = []
        self.active = False

    @contextmanager
    def borrow(self, model_name, *, cancelled):
        assert model_name == "YOLOv8n"
        assert not cancelled()
        self.active = True
        try:
            yield self
        finally:
            self.active = False

    def detect(self, image, *, confidence, iou, annotate):
        assert self.active
        self.calls.append((confidence, iou, annotate, image.mean()))
        return {"detections": [
            {"class": "person", "confidence": .9, "bbox": [16, 16, 56, 64]},
            {"class": "car", "confidence": .15, "bbox": [76, 26, 102, 50]},
        ], "device": "cpu"}


def test_callback_tracks_visible_detections_and_preserves_timestamps():
    detector = Detector()
    session = WebcamSession(detector.borrow, "YOLOv8n")
    frame = make_frame()
    original = frame.to_ndarray(format="bgr24")
    assert session.snapshot()["status"] == "waiting"

    for _ in range(2):
        output = session.recv(frame)
        assert (output.pts, output.time_base) == (frame.pts, frame.time_base)
        annotated = output.to_ndarray(format="bgr24")
        assert annotated.shape == original.shape
        assert not np.array_equal(original, annotated)
        assert detector.calls[-1][:3] == (.10, .45, False)
        assert detector.calls[-1][3] > original.mean()
        assert not detector.active

    state = session.snapshot()
    assert (state["status"], state["device"], state["frames"]) == ("live", "cpu", 2)
    assert state["fps"] > 0
    assert state["counts"]["visible_by_class"] == {"person": 1}
    assert state["counts"]["unique_by_class"] == {"person": 1}
    state["counts"]["visible_by_class"].clear()
    assert session.snapshot()["counts"]["visible_by_class"] == {"person": 1}
    session.close()
    session.close()
    assert session.recv(frame) is frame
    assert session.snapshot()["status"] == "stopped"
    assert len(detector.calls) == 2

    restarted = WebcamSession(detector.borrow, "YOLOv8n")
    assert restarted.snapshot()["counts"]["unique"] == 0
    restarted.recv(frame)
    assert restarted.snapshot()["counts"]["unique"] == 1
    restarted.close()


def test_can_disable_tracking_and_enhancement():
    frame = make_frame()
    detector = Detector()
    session = WebcamSession(detector.borrow, "YOLOv8n", tracking=False, enhancement=False,
                            confidence=.7, iou=.3)
    session.recv(frame)
    assert detector.calls == [(.7, .3, False, frame.to_ndarray(format="bgr24").mean())]
    counts = session.snapshot()["counts"]
    assert counts["visible"] == 1
    assert counts["unique"] == 0
    session.close()


@pytest.mark.parametrize("error", [RuntimeError("camera frame failed"), MemoryError()])
def test_inference_error_releases_model_and_disables_future_frames(error):
    frame = make_frame()
    detector = Detector()
    def fail(*args, **kwargs):
        raise error
    detector.detect = fail
    session = WebcamSession(detector.borrow, "YOLOv8n")
    assert session.recv(frame) is frame
    assert not detector.active
    assert session.snapshot()["status"] == "error"
    assert session.snapshot()["error"]
    session.close()
    assert session.recv(frame) is frame
    assert session.snapshot()["status"] == "error"
    assert session.snapshot()["frames"] == 0


def test_close_and_late_callbacks_do_not_block_running_inference():
    entered, resume, closed = Event(), Event(), Event()
    frame = make_frame()
    detector = Detector()
    detect = detector.detect
    def block(*args, **kwargs):
        entered.set()
        assert resume.wait(5)
        return detect(*args, **kwargs)
    detector.detect = block
    session = WebcamSession(detector.borrow, "YOLOv8n")
    results = []
    worker = Thread(target=lambda: results.append(session.recv(frame)))
    worker.start()
    try:
        assert entered.wait(5)
        assert session.recv(frame) is frame
        def close():
            session.close()
            closed.set()
        stopper = Thread(target=close)
        stopper.start()
        assert closed.wait(2)
        stopper.join(2)
        assert session.snapshot()["status"] == "stopped"
    finally:
        resume.set()
        worker.join(5)
    assert not worker.is_alive() and not detector.active
    assert results == [frame]
    assert session.snapshot()["frames"] == 0


def test_track_ended_while_waiting_for_model():
    entered = Event()
    frame = make_frame()

    @contextmanager
    def busy_model(model_name, *, cancelled):
        entered.set()
        for _ in range(100):
            if cancelled():
                raise InterruptedError("Cancelled while waiting for the model")
            Event().wait(.01)
        pytest.fail("The model wait was never cancelled")
        yield

    session = WebcamSession(busy_model, "YOLOv8n")
    worker = Thread(target=session.recv, args=(frame,))
    worker.start()
    try:
        assert entered.wait(2)
    finally:
        session.close()
        worker.join(2)
    assert not worker.is_alive()
    assert session.snapshot()["status"] == "stopped"
    assert session.snapshot()["error"] is None
