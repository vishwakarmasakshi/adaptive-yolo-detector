import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from ultralytics.utils import YAML

from evaluation import accuracy
from evaluation.dataset import CLASS_IDS, dataset_fingerprint, load_split


@pytest.fixture
def dataset(tmp_path):
    for d in ("images", "labels"):
        (tmp_path / d / "val").mkdir(parents=True)
    val = tmp_path / "images/val"
    for name in ("target", "background"):
        assert cv2.imwrite(str(val / f"{name}.png"), np.full((32, 64, 3), 120, np.uint8))
    (tmp_path / "labels/val/target.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (tmp_path / "labels/val/background.txt").touch()
    config = tmp_path / "data.yaml"
    YAML.save(config, {"names": list(CLASS_IDS), "val": "images/val"})
    return config


def test_split_resolves_manifest_and_empty_labels(dataset):
    config = YAML.load(dataset)
    (dataset.parent / "files.txt").write_text("./images/val/target.png\n./images/val/background.png\n")
    config["val"] = "files.txt"
    config["names"] = dict(enumerate(CLASS_IDS))
    YAML.save(dataset, config)
    samples = load_split(dataset, "val")
    assert samples[0].boxes.shape == (0, 5)
    assert samples[1].boxes.shape == (1, 5)
    digest = dataset_fingerprint(samples)
    samples[1].label.write_text("0 .5 .5 1 1\n")
    assert digest != dataset_fingerprint(samples)


def test_missing_annotations_and_invalid_boxes(dataset):
    label = dataset.parent / "labels/val/target.txt"
    label.write_text("0 .5 .5 nan 1")
    with pytest.raises(ValueError, match="normalized"):
        load_split(dataset, "val")
    label.unlink()
    with pytest.raises(FileNotFoundError, match="empty .txt"):
        load_split(dataset, "val")


def test_mapping_and_split_overlap(dataset):
    conf = YAML.load(dataset)
    conf["test"] = conf["val"]
    YAML.save(dataset, conf)
    with pytest.raises(ValueError, match="overlaps"):
        load_split(dataset, "test")
    conf["names"][1] = "truck"
    YAML.save(dataset, conf)
    with pytest.raises(ValueError, match="weights"):
        load_split(dataset, "val")


def test_confidence_ranked_matches_and_absent_class():
    labels = np.array([[0, .5, .5, .5, .5], [2, .5, .5, .5, .5]])
    def box(name, score):
        return {"class": name, "bbox": [16, 8, 48, 24], "confidence": score}

    stats = accuracy.score_image(labels, (32, 64), [box("person", .8), box("car", .9),
                                                   box("truck", .15), box("person", .99)])
    overall, rows = accuracy.summarize([stats], .25)
    assert overall["predictions"] == 3
    assert overall["targets"] == 2
    assert overall["precision"] == pytest.approx(1 / 3)
    assert overall["recall"] == pytest.approx(.5)
    assert overall["f1"] == pytest.approx(.4)
    assert overall["map50_95"] == pytest.approx(1.)
    assert rows[1]["predictions"] == 1 and rows[1]["map50"] is None
    assert rows[2]["recall"] == 0.  # low-score TP contributes to AP only


def test_no_predictions_and_two_matching_thresholds():
    labels = np.array([[0, .5, .5, 1., 1.]])
    no_predictions = accuracy.score_image(labels, (60, 100), [])
    overall, _ = accuracy.summarize([no_predictions], .25)
    assert overall["map50_95"] == overall["f1"] == 0
    predictions = [{"class": "person", "bbox": [0, 0, 75, 60], "confidence": .9}]
    matches, *_ = accuracy.score_image(labels, (60, 100), predictions)
    assert matches[0, 0] and not matches[0, -1]


def test_evaluation_creates_four_complete_reports_without_changing_dataset(dataset, tmp_path, monkeypatch):
    samples = load_split(dataset, "val")
    before = dataset_fingerprint(samples)
    weights = tmp_path / "testweights.bin"
    weights.write_bytes(b"offline test double")
    monkeypatch.setattr(accuracy.settings, "MODEL_PATHS", dict.fromkeys(("YOLOv8n", "YOLOv8s"), weights))
    class Detector:
        def __init__(self, name, device):
            self.model = SimpleNamespace(names=dict(enumerate(CLASS_IDS)))

        def detect(self, image, **kwargs):
            return {"device": "cpu", "detections": [], "counts": {}}

    monkeypatch.setattr(accuracy, "ObjectDetector", Detector)
    output = accuracy.evaluate(dataset, tmp_path / "reports")
    with (output / "accuracy.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["experiment"] for r in rows] == ["E1", "E2", "E3", "E4"]
    assert all(r["targets"] == "1" and r["map50"] == "0.0" for r in rows)
    with (output / "per_class.csv").open() as f:
        details = list(csv.DictReader(f))
    assert len(details) == 24
    assert details[1]["map50"] == ""
    assert (output / "accuracy.png").stat().st_size > 0
    assert (output / "per_class.png").stat().st_size > 0
    assert json.loads((output / "metadata.json").read_text())["dataset_fingerprint"] == before
    assert dataset_fingerprint(samples) == before
    with pytest.raises(FileExistsError):
        accuracy.evaluate(dataset, output)


def test_missing_dataset_or_no_targets_publishes_nothing(dataset, tmp_path):
    out = tmp_path / "reports"
    with pytest.raises(FileNotFoundError):
        accuracy.evaluate(tmp_path / "absent.yaml", out)
    (dataset.parent / "labels/val/target.txt").write_text("")
    with pytest.raises(ValueError, match="No labeled targets"):
        accuracy.evaluate(dataset, out)
    assert not out.exists()
