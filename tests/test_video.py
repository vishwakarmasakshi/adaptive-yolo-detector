from threading import Event

import cv2
import numpy as np
import pytest

from core import video_processor as video


def write_clip(path, frames=8):
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, 12.0, (128, 96))
    assert writer.isOpened()
    try:
        for i in range(frames):
            image = np.full((96, 128, 3), 90 + i, np.uint8)
            cv2.rectangle(image, (30, 14+i*3), (58, 54+i*3), (200, 210, 200), -1)
            writer.write(image)
    finally:
        writer.release()
    return path


class MovingDetector:
    def __init__(self):
        self.calls = []

    def detect(self, image, confidence, iou, *, annotate):
        i = len(self.calls)
        self.calls.append((confidence, iou, annotate))
        return {"device": "cpu", "detections": [
            {"class": "person", "confidence": 0.91, "bbox": [30, 14 + 3*i, 58, 54 + 3*i]},
            {"class": "car", "confidence": 0.18, "bbox": [75, 16, 99, 30]},
        ]}


@pytest.mark.parametrize("extension", [".avi", ".mp4", ".mov"])
def test_stream_each_container_to_readable_mp4(tmp_path, extension):
    source = write_clip(tmp_path / ("input" + extension))
    original = source.read_bytes()
    output = tmp_path / "result.mp4"
    detector = MovingDetector()
    progress = []
    result = video.process_video(source, output, detector, mode="original", tracking=False,
                                 on_progress=progress.append)

    assert source.read_bytes() == original
    assert detector.calls == [(0.25, 0.45, False)] * 8
    assert result["frames_processed"] == result["total_frames"] == 8
    assert result["source_fps"] == 12
    assert result["elapsed_seconds"] > 0 and result["processing_fps"] > 0
    assert result["quality"]["brightness"] > 0 and result["applied_methods"] == []
    assert result["counts"]["visible_by_class"] == {"person": 1}
    assert result["counts"]["unique"] == result["counts"]["crossings"] == 0
    assert not result["cancelled"]
    assert progress[0]["frames_processed"] == 1
    assert progress[-1] == result
    reader = cv2.VideoCapture(str(output))
    try:
        ok, frame = reader.read()
        assert ok and frame.shape[:2] == (96, 128)
        # The colored bounding-box edge survives the video codec.
        assert int(frame[30, 30, 1]) - int(frame[30, 30, 2]) > 20
        count = 1
        while reader.read()[0]:
            count += 1
        assert count == 8
    finally:
        reader.release()


def test_bytetrack_restarts_and_counts_a_crossing(tmp_path):
    source = write_clip(tmp_path / "clip.avi")
    for name in ("first.mp4", "second.mp4"):
        detector = MovingDetector()
        result = video.process_video(source, tmp_path / name, detector, tracking=True,
                                     mode="original", line_position=0.5)
        assert detector.calls[0] == (0.1, 0.45, False)
        assert result["counts"] == {"visible": 1, "visible_by_class": {"person": 1},
                                    "unique": 1, "unique_by_class": {"person": 1},
                                    "crossings": 1, "crossings_by_class": {"person": 1}}


def test_cancel_discards_partial_output(tmp_path):
    source = write_clip(tmp_path / "clip.avi")
    output = tmp_path / "out" / "result.mp4"
    stop = Event()
    result = video.process_video(source, output, MovingDetector(), tracking=False,
                                 on_progress=lambda stats: stop.set(), cancelled=stop.is_set)
    assert result["cancelled"] and result["frames_processed"] == 1
    assert list(output.parent.iterdir()) == []


def test_detector_error_discards_partial_output(tmp_path):
    class FailingDetector(MovingDetector):
        def detect(self, *args, **kwargs):
            if self.calls:
                raise RuntimeError("inference failed")
            return super().detect(*args, **kwargs)

    output = tmp_path / "out" / "result.mp4"
    with pytest.raises(RuntimeError, match="inference failed"):
        video.process_video(write_clip(tmp_path / "clip.avi"), output, FailingDetector(), tracking=False)
    assert list(output.parent.iterdir()) == []


@pytest.mark.parametrize(("filename", "content"), [
    ("empty.mp4", b""), ("broken.mov", b"damaged"), ("still.gif", b"GIF89a"),
    ("truncated.mp4", b"\x00\x00\x00\x14ftypisom" + bytes(32)),
])
def test_invalid_video_files(tmp_path, filename, content):
    source = tmp_path / filename
    source.write_bytes(content)
    output = tmp_path / "result.mp4"
    with pytest.raises(ValueError):
        video.process_video(source, output, MovingDetector(), tracking=False)
    assert not output.exists()


def test_fails_cleanly_if_no_encoder_available(tmp_path, monkeypatch):
    source = write_clip(tmp_path / "clip.avi")

    class Unavailable:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: Unavailable())
    directory = tmp_path / "output"
    with pytest.raises(OSError, match="encoder"):
        video.process_video(source, directory / "result.mp4", MovingDetector(), tracking=False)
    assert list(directory.iterdir()) == []


def test_existing_video_is_preserved(tmp_path):
    source = write_clip(tmp_path / "clip.mp4")
    original = source.read_bytes()
    with pytest.raises(FileExistsError):
        video.process_video(source, source, MovingDetector())
    assert source.read_bytes() == original


def test_mode_changes_are_smoothed_across_frames():
    enhancer = video.FrameEnhancer("auto", ())
    normal = np.full((24, 32, 3), 128, np.uint8)
    dark = np.full_like(normal, 40)
    sequence = [normal, dark, normal, dark, dark, dark, normal, normal, normal]
    selected = [enhancer.process(frame)[2] for frame in sequence]
    assert selected == [[], [], [], [], [], ["gamma"], ["gamma"], ["gamma"], []]
    assert video.FrameEnhancer("auto", ()).process(dark)[2] == ["gamma"]
