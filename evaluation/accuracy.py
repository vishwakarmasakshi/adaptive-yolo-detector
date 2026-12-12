"""Evaluate both trained detectors on a local labeled YOLO split, one model at a time."""

import argparse
import csv
import gc
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ultralytics.utils.metrics import _match_iou, ap_per_class, bbox_ioa

from config import settings
from core.detector import ObjectDetector
from core.enhancement import enhance_image
from core.tracker import CLASS_IDS
from evaluation.dataset import dataset_fingerprint, load_split
from utils.file_handler import decode_image


MATCH_IOUS = np.linspace(0.5, 0.95, 10)
AP_SCORE_FLOOR = 0.001


def score_image(labels, shape, detections):
    """Match confidence-ranked predictions one-to-one to same-class boxes per image."""
    height, width = shape[:2]
    target_class = labels[:, 0].astype(int)
    centers = labels[:, 1:3]
    half_sizes = labels[:, 3:5] / 2
    gt_boxes = np.concatenate([centers - half_sizes, centers + half_sizes], axis=1)
    gt_boxes = np.clip(gt_boxes, 0, 1) * np.array([width, height, width, height])
    ranked = sorted(detections, key=lambda d: d["confidence"], reverse=True)
    scores = np.array([d["confidence"] for d in ranked])
    classes = np.array([CLASS_IDS[d["class"]] for d in ranked], dtype=int)
    pred_boxes = np.array([d["bbox"] for d in ranked]).reshape(-1, 4)
    matches = np.zeros((len(ranked), len(MATCH_IOUS)), dtype=bool)
    if len(labels) and ranked:
        ious = bbox_ioa(gt_boxes, pred_boxes, iou=True)
        ious *= target_class[:, None] == classes[None, :]
        matches = _match_iou(ious, MATCH_IOUS)
    return matches, scores, classes, target_class


def _rates(targets, predictions, true_positives):
    precision = true_positives / predictions if predictions else 0.
    recall = true_positives / targets if targets else 0.
    f1 = 2 * true_positives / (targets + predictions) if targets + predictions else 0.
    return {"targets": targets, "predictions": predictions, "precision": precision, "recall": recall, "f1": f1}


def summarize(image_stats, confidence):
    matches, scores, classes, targets = (np.concatenate(items) for items in zip(*image_stats))
    if not len(targets):
        raise ValueError("This split has no annotated objects. Accuracy evaluation requires labeled targets.")
    ap_results = ap_per_class(matches, scores, classes, targets)
    aps, ap_classes = ap_results[5:7]
    by_class = dict(zip(ap_classes, aps))
    kept = scores >= confidence
    per_class = []
    for name, class_id in CLASS_IDS.items():
        selected = kept & (classes == class_id)
        n_targets = int((targets == class_id).sum())
        row = _rates(n_targets, int(selected.sum()), int(matches[selected, 0].sum()))
        if n_targets:
            row.update(map50=float(by_class[class_id][0]), map50_95=float(by_class[class_id].mean()))
        else:
            # Keep false-positive counts visible. Accuracy of an absent class is unmeasured.
            row.update(precision=None, recall=None, f1=None, map50=None, map50_95=None)
        per_class.append({"class_id": class_id, "class_name": name, **row})
    overall = _rates(len(targets), int(kept.sum()), int(matches[kept, 0].sum()))
    overall.update(map50=float(aps[:, 0].mean()), map50_95=float(aps.mean()))
    return overall, per_class


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_reports(output, summary, details):
    from matplotlib.figure import Figure

    metrics = {"precision": "Precision", "recall": "Recall", "f1": "F1", "map50": "mAP50", "map50_95": "mAP50–95"}
    for filename, title, labels in (
        ("accuracy", "Overall detection performance", list(metrics.values())),
        ("per_class", "AP50–95 by class", list(CLASS_IDS)),
    ):
        fig = Figure(figsize=(9, 4.6), layout="constrained")
        ax = fig.subplots()
        centers = np.arange(len(labels))
        for index, row in enumerate(summary):
            values = ([row[k] for k in metrics] if filename == "accuracy" else
                      [r["map50_95"] if r["map50_95"] is not None else np.nan
                       for r in details if r["experiment"] == row["experiment"]])
            ax.bar(centers + (index - 1.5) * .2, values, .19,
                   label=f"{row['experiment']} · {row['model']} · {row['input']}")
        if filename == "per_class":
            for i, name in enumerate(labels):
                if all(r["targets"] == 0 for r in details if r["class_name"] == name):
                    ax.text(i, .025, "N/A", ha="center", color="dimgray", fontsize=9)
        ax.set(ylim=(0, 1.05), xticks=centers, xticklabels=labels, title=title, ylabel="Score")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2, fontsize=8)
        fig.savefig(output / f"{filename}.png", dpi=150)


def evaluate(data, output, *, split="val", confidence=settings.CONFIDENCE_THRESHOLD,
             iou=settings.IOU_THRESHOLD, device="cpu"):
    """Publish one complete report directory; source images and labels are read-only."""
    data, output = Path(data).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new report directory; {output} already exists.")
    if split not in {"val", "test"} or device not in {"cpu", "mps"}:
        raise ValueError("Accuracy reports require val or test, and a fixed cpu or mps device.")
    if not AP_SCORE_FLOOR <= confidence <= 1 or not 0 <= iou <= 1:
        raise ValueError("Reporting confidence must be between 0.001 and 1, and NMS IoU between 0 and 1.")
    samples = load_split(data, split)
    if not any(len(s.boxes) for s in samples):
        raise ValueError(f"No labeled targets in {split}. Accuracy evaluation is pending.")
    fingerprint = dataset_fingerprint(samples)
    summary, details = [], []
    for model_idx, model_name in enumerate(("YOLOv8n", "YOLOv8s")):
        detector = ObjectDetector(model_name, device=device)
        expected = {i: name for name, i in CLASS_IDS.items()}
        if detector.model.names != expected:
            raise ValueError(f"The {model_name} checkpoint class mapping differs from the dataset.")
        for adaptive in (False, True):
            common = {"experiment": f"E{1 + model_idx + 2 * adaptive}", "model": model_name,
                      "input": "Adaptive" if adaptive else "Original", "split": split, "images": len(samples)}
            stats = []
            for sample in samples:
                image = decode_image(sample.image.read_bytes())
                if adaptive:
                    image = enhance_image(image)["image"]
                result = detector.detect(image, confidence=AP_SCORE_FLOOR, iou=iou, annotate=False)
                if result["device"] != device:
                    raise RuntimeError("Inference switched devices. Repeat the run with --device cpu for a consistent comparison.")
                stats.append(score_image(sample.boxes, image.shape, result["detections"]))
            metrics, rows = summarize(stats, confidence)
            summary.append({**common, **metrics})
            details.extend({**common, **row} for row in rows)
        del detector
        gc.collect()
    summary.sort(key=lambda r: r["experiment"])
    details.sort(key=lambda r: (r["experiment"], r["class_id"]))
    metadata = {
        "dataset": str(data), "dataset_fingerprint": fingerprint, "split": split, "images": len(samples),
        "confidence": confidence, "ap_confidence_floor": AP_SCORE_FLOOR, "nms_iou": iou,
        "match_iou": 0.5, "map_iou_thresholds": MATCH_IOUS.round(2).tolist(), "device": device,
        "image_size": settings.IMAGE_SIZE, "batch_size": 1, "machine": platform.machine(),
        "ultralytics": version("ultralytics"), "torch": version("torch"), "opencv": version("opencv-python"),
        "precision_recall_f1": "Micro-averaged at the reporting confidence and matching IoU. AP averages over classes with targets.",
        "quality_thresholds": {key: getattr(settings, key) for key in
                               ("LOW_BRIGHTNESS_THRESHOLD", "HIGH_BRIGHTNESS_THRESHOLD", "LOW_CONTRAST_THRESHOLD", "BLUR_THRESHOLD")},
        "weights_sha256": {},
    }
    for name, path in settings.MODEL_PATHS.items():
        with path.open("rb") as stream:
            metadata["weights_sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        _write_csv(stage / "accuracy.csv", summary)
        _write_csv(stage / "per_class.csv", details)
        _plot_reports(stage, summary, details)
        (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local YOLO detect dataset YAML, with the six trained class IDs.")
    parser.add_argument("--output", type=Path, required=True, help="New report directory, e.g. outputs/reports/validation.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confidence", type=float, default=settings.CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou", type=float, default=settings.IOU_THRESHOLD, help="NMS IoU, shared by all four experiments.")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    try:
        path = evaluate(args.data, args.output, split=args.split, confidence=args.confidence, iou=args.iou, device=args.device)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Accuracy evaluation failed: {error}\n")
    print(f"Accuracy and per-class reports saved in {path}")


if __name__ == "__main__":
    main()
