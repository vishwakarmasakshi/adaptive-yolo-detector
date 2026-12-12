"""Measure the four single-image detection pipelines using local weights and images."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import multiprocessing
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import psutil

from config import settings


EXPERIMENTS = (
    ("E1", "YOLOv8n", "Original"),
    ("E2", "YOLOv8s", "Original"),
    ("E3", "YOLOv8n", "Adaptive"),
    ("E4", "YOLOv8s", "Adaptive"),
)
TIMING_FIELDS = ("experiment", "repeat", "image", "decode_ms", "enhancement_ms",
                 "prediction_ms", "end_to_end_ms", "detections", "applied_methods", "rss_mib")
MIB = 1024 ** 2


class RssSampler:
    """Sample process resident memory during model loading, warm-up and inference."""

    def __init__(self):
        self.process = psutil.Process()
        self.done = Event()
        self.peak = self.process.memory_info().rss

    def _poll(self):
        while not self.done.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)


def _time_image(path, detector, input_mode, device, confidence, iou):
    import torch

    from core.enhancement import enhance_image
    from utils.file_handler import MAX_UPLOAD_BYTES, decode_image

    if device == "mps":
        torch.mps.synchronize()
    start = perf_counter()
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError(f"Image exceeds the supported size: {path.name}")
    try:
        image = decode_image(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"Could not decode {path.name}: {exc}") from exc
    decoded = perf_counter()
    methods = []
    if input_mode == "Adaptive":
        enhanced = enhance_image(image, "auto")
        image = enhanced["image"]
        methods = enhanced["applied_methods"]
    predict_start = perf_counter()
    result = detector.detect(image, confidence=confidence, iou=iou, annotate=False)
    if result["device"] != device:
        raise RuntimeError(f"Expected {device}, but inference used {result['device']}. "
                           "Rerun the full benchmark on CPU for a consistent comparison.")
    if device == "mps":
        torch.mps.synchronize()
    end = perf_counter()
    return {
        "decode_ms": (decoded - start) * 1000,
        "enhancement_ms": (predict_start - decoded) * 1000 if input_mode == "Adaptive" else 0.0,
        "prediction_ms": (end - predict_start) * 1000,
        "end_to_end_ms": (end - start) * 1000,
        "detections": result["total_objects"],
        "applied_methods": ",".join(methods),
    }


def _run_experiment(experiment, root, files, staging, device, repeats, warmup, confidence, iou):
    from core.detector import ObjectDetector

    name, model_name, input_mode = experiment
    sums = dict(prediction_ms=0.0, enhancement_ms=0.0, end_to_end_ms=0.0)
    with RssSampler() as memory:
        detector = ObjectDetector(model_name, device=device)
        if detector.device != device:
            raise RuntimeError(f"The requested {device} device is unavailable. Use --device cpu.")
        for index in range(warmup):
            _time_image(root / files[index % len(files)], detector, input_mode, device, confidence, iou)
        with (staging / "timings.csv").open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=TIMING_FIELDS)
            for repeat in range(1, repeats + 1):
                for file in files:
                    row = _time_image(root / file, detector, input_mode, device, confidence, iou)
                    for metric in sums:
                        sums[metric] += row[metric]
                    writer.writerow(dict(experiment=name, repeat=repeat, image=file,
                                         rss_mib=memory.process.memory_info().rss / MIB, **row))

    count = len(files) * repeats
    return {
        "experiment": name, "model": model_name, "input": input_mode, "device": device,
        "images": len(files), "repeats": repeats, "samples": count,
        "model_size_mib": settings.MODEL_PATHS[model_name].stat().st_size / MIB,
        **{key: total / count for key, total in sums.items()},
        "fps": count * 1000 / sums["end_to_end_ms"],
        "peak_sampled_rss_mib": memory.peak / MIB,
    }


def _plot(rows, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7.2), layout="constrained")
    FigureCanvasAgg(fig)
    charts = (
        ("model_size_mib", "Checkpoint size (MiB)"),
        ("prediction_ms", "Prediction (ms/image)"),
        ("enhancement_ms", "Quality analysis and filtering (ms/image)"),
        ("end_to_end_ms", "End-to-end latency (ms/image)"),
        ("fps", "End-to-end throughput (images/s)"),
        ("peak_sampled_rss_mib", "Peak sampled process RSS (MiB)"),
    )
    for ax, (key, title) in zip(fig.subplots(2, 3).flat, charts):
        for mode, offset, color in (("Original", -0.18, "#355473"), ("Adaptive", 0.18, "#008273")):
            items = [row for row in rows if row["input"] == mode]
            bars = ax.bar([i + offset for i in range(len(items))],
                          [row[key] for row in items], width=.34, label=mode, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set(xticks=[0, 1], xticklabels=["YOLOv8n", "YOLOv8s"], title=title)
        ax.set_ylim(0, max(1, max(row[key] for row in rows) * 1.22))
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.suptitle(f"Single-image runtime on {rows[0]['device'].upper()} · "
                 f"{rows[0]['images']} images × {rows[0]['repeats']} passes")
    fig.savefig(path, dpi=135)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(images, output, *, device="cpu", repeats=3, warmup=2,
              confidence=settings.CONFIDENCE_THRESHOLD, iou=settings.IOU_THRESHOLD):
    """Write a new report directory after all four experiments succeed."""
    root, destination = Path(images), Path(output)
    if not root.is_dir():
        raise ValueError(f"Image directory does not exist: {root}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Report already exists: {destination}. Choose a new --output directory.")
    if device not in {"cpu", "mps"} or repeats < 1 or warmup < 1:
        raise ValueError("Use cpu or mps and positive counts for repeats and warm-up.")
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (confidence, iou)):
        raise ValueError("Confidence and IoU must be between zero and one.")
    files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise ValueError(f"No JPG, JPEG or PNG files found in {root}.")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device, "repeats": repeats, "warmup_images_per_experiment": warmup,
        "image_size": settings.IMAGE_SIZE, "confidence": confidence, "iou": iou, "batch_size": 1,
        "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": psutil.cpu_count(), "system_memory_mib": psutil.virtual_memory().total / MIB,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "ultralytics", "opencv-python", "numpy", "Pillow", "psutil")},
        "input_sha256": {file: _digest(root / file) for file in files},
        "model_sha256": {model: _digest(path) for model, path in settings.MODEL_PATHS.items()},
        "quality_thresholds": {
            "low_brightness": settings.LOW_BRIGHTNESS_THRESHOLD, "high_brightness": settings.HIGH_BRIGHTNESS_THRESHOLD,
            "low_contrast": settings.LOW_CONTRAST_THRESHOLD, "blur": settings.BLUR_THRESHOLD,
        },
        "timing": "Mean per image after warm-up. End-to-end covers file read, decoding, adaptive analysis/filters "
                  "when enabled and extraction of YOLO boxes. Excludes rendering, model load and report I/O. "
                  "MPS synchronized around prediction timing. FPS is samples divided by summed end-to-end seconds.",
        "memory": "Absolute process RSS sampled every 10 ms during model loading, warm-up and prediction in a fresh "
                  "process per experiment. Brief peaks may be missed. GPU allocator memory is not measured.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "report"
        staging.mkdir()
        with (staging / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=TIMING_FIELDS).writeheader()
        summaries = []
        with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            for experiment in EXPERIMENTS:
                future = pool.submit(_run_experiment, experiment, root, files, staging,
                                     device, repeats, warmup, confidence, iou)
                summaries.append(future.result())
        with (staging / "benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        (staging / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _plot(summaries, staging / "performance.png")
        staging.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=settings.DATA_DIR / "images")
    parser.add_argument("--output", type=Path, default=settings.OUTPUTS_DIR / "reports" / "runtime",
                        help="New directory for the CSVs, graph and run metadata.")
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--confidence", type=float, default=settings.CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou", type=float, default=settings.IOU_THRESHOLD)
    args = parser.parse_args()
    try:
        report = benchmark(**vars(args))
    except (OSError, ValueError, RuntimeError, MemoryError) as exc:
        sys.exit(f"Benchmark failed: {exc}")
    print(f"Runtime comparison saved to {report}")


if __name__ == "__main__":
    main()
