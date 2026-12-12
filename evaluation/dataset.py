"""Read local YOLO detection splits and validate normalized box annotations."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
from ultralytics.data.utils import img2label_paths
from ultralytics.utils import YAML

from core.tracker import CLASS_IDS


@dataclass
class Sample:
    image: Path
    label: Path
    boxes: np.ndarray


def _local_path(root, entry):
    if not isinstance(entry, str) or not entry.strip() or "://" in entry:
        raise ValueError(f"Expected a local file or directory path, got {entry!r}")
    return (root / Path(entry).expanduser()).resolve()


def _split_images(root, entry):
    paths = []
    for item in entry if isinstance(entry, list) else [entry]:
        path = _local_path(root, item)
        if path.is_dir():
            paths.extend(p.resolve() for p in sorted(path.rglob("*")) if p.is_file()
                         and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
        elif path.is_file() and path.suffix.lower() == ".txt":
            paths.extend(_local_path(path.parent, line.strip()) for line in path.read_text().splitlines() if line.strip())
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Dataset split path is missing: {path}")
    for path in paths:
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Only JPEG and PNG images are supported in this application: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Dataset image is missing: {path}")
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Each split must contain one or more distinct images.")
    return sorted(paths)


def _read_boxes(label):
    if not label.is_file():
        raise FileNotFoundError(f"Missing label {label}. Supply an empty .txt for a verified background image.")
    rows = []
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_text, *coordinates = line.split()
            class_id = int(class_text)
            x, y, w, h = map(float, coordinates)
            if class_id not in CLASS_IDS.values() or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{label}:{number}: expected a class ID 0–5 and normalized x_center y_center width height.") from error
        rows.append([class_id, x, y, w, h])
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def read_config(data):
    path = Path(data).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Labeled dataset YAML is missing: {path}")
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Supply a local .yaml or .yml dataset configuration.")
    config = YAML.load(path)
    names = config.get("names")
    expected = {i: name for name, i in CLASS_IDS.items()}
    if isinstance(names, list):
        names = dict(enumerate(names))
    if names != expected or config.get("nc", len(expected)) != len(expected):
        raise ValueError(f"Dataset names must match the trained weights: {expected}")
    return config, _local_path(path.parent, config.get("path", "."))


def load_split(data, split):
    """Resolve split directories or image manifests relative to the dataset root.

    Manifest entries resolve against the manifest's directory. Test files
    must be disjoint from configured validation and training files.
    """
    config, root = read_config(data)
    if split not in {"train", "val", "test"} or not config.get(split):
        raise ValueError(f"No {split!r} split is configured in the dataset YAML.")
    images = _split_images(root, config[split])
    if split in {"val", "test"}:
        for other in (["train"] if split == "val" else ["train", "val"]):
            if config.get(other):
                common = set(images).intersection(_split_images(root, config[other]))
                if common:
                    raise ValueError(f"{split} overlaps {other} at {min(common)}. Supply independent splits.")
    labels = [Path(p) for p in img2label_paths(images)]
    if len(set(labels)) != len(labels):
        raise ValueError("Two images map to the same YOLO label file. Use distinct image stems.")
    return [Sample(img, label, _read_boxes(label)) for img, label in zip(images, labels)]


def dataset_fingerprint(samples):
    """Content hash of the image/label pairs, independent of directory location."""
    digest = hashlib.sha256()
    for sample in samples:
        for path in (sample.image, sample.label):
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()
