import csv
from concurrent.futures import Future
import json

import cv2
import numpy as np
import pytest

from core import detector as detector_module
from evaluation import benchmark as bench


class InlinePool:
    """Keep fake detector calls in this test process."""

    def __init__(self, **kwargs):
        assert kwargs["max_workers"] == 1 and kwargs["max_tasks_per_child"] == 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


@pytest.fixture
def images(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    gray = np.indices((32, 32)).sum(axis=0).astype(np.uint8)
    assert cv2.imwrite(str(root / "b.jpg"), gray)
    assert cv2.imwrite(str(root / "a.png"), 255 - gray)
    return root


@pytest.fixture
def simulated_models(monkeypatch, tmp_path):
    calls = []
    class Detector:
        def __init__(self, name, device):
            self.model_name, self.device = name, device

        def detect(self, image, *, confidence, iou, annotate):
            calls.append((self.model_name, confidence, iou, annotate))
            return {"device": self.device, "total_objects": 0}

    weights = {}
    for name in ("YOLOv8n", "YOLOv8s"):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(b"test weights")
        weights[name] = path
    monkeypatch.setattr(bench.settings, "MODEL_PATHS", weights)
    monkeypatch.setattr(bench, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(detector_module, "ObjectDetector", Detector)
    return calls


def test_benchmark_reports_only_measured_samples(tmp_path, images, simulated_models):
    output = bench.benchmark(images, tmp_path / "report", repeats=2, warmup=1)
    with (output / "benchmark.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (output / "timings.csv").open() as f:
        times = list(csv.DictReader(f))
    assert [(r["experiment"], r["model"], r["input"]) for r in rows] == list(bench.EXPERIMENTS)
    assert [r["image"] for r in times] == ["a.png", "b.jpg"] * 8
    assert len(simulated_models) == 4 * (1 + 2 * 2)
    assert {(c, i, a) for _, c, i, a in simulated_models} == {(0.25, 0.45, False)}
    for row in rows:
        assert row["samples"] == "4"
        assert float(row["fps"]) == pytest.approx(1000 / float(row["end_to_end_ms"]))
        assert float(row["peak_sampled_rss_mib"]) > 0
        assert (float(row["enhancement_ms"]) > 0) == (row["input"] == "Adaptive")
    manifest = json.loads((output / "metadata.json").read_text())
    assert list(manifest["input_sha256"]) == ["a.png", "b.jpg"]
    assert (output / "performance.png").read_bytes().startswith(b"\x89PNG")


def test_invalid_image_never_publishes_partial_report(tmp_path, images, simulated_models):
    (images / "broken.jpg").write_bytes(b"")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="broken.jpg"):
        bench.benchmark(images, output, repeats=1)
    assert not output.exists()


def test_existing_report_is_preserved(tmp_path, images):
    output = tmp_path / "report"
    output.mkdir()
    marker = output / "benchmark.csv"
    marker.write_text("prior run")
    with pytest.raises(FileExistsError):
        bench.benchmark(images, output)
    assert marker.read_text() == "prior run"


def test_device_switch_stops_the_run(images, monkeypatch):
    import torch
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)

    class FallbackDetector:
        def detect(self, *args, **kwargs):
            return {"device": "cpu", "total_objects": 0}

    with pytest.raises(RuntimeError, match="inference used cpu"):
        bench._time_image(images / "b.jpg", FallbackDetector(), "Original", "mps", 0.25, 0.45)
