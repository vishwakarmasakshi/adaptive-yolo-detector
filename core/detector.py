from collections import Counter
from numbers import Real
import re
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from config.settings import (
    CONFIDENCE_THRESHOLD, DEFAULT_MODEL, DEVICE, IMAGE_SIZE, IOU_THRESHOLD, MODEL_PATHS,
)


class ObjectDetector:
    """Run one local YOLO checkpoint on MPS or CPU."""

    def __init__(self, model_name=DEFAULT_MODEL, device=None):
        if model_name not in MODEL_PATHS:
            raise ValueError(f"Unknown model {model_name!r}. Choose from {tuple(MODEL_PATHS)}.")
        model_path = MODEL_PATHS[model_name]
        if not model_path.is_file():
            raise FileNotFoundError(f"Model weights are missing: {model_path}")
        requested = DEVICE if device is None else device
        if requested not in ("auto", "mps", "cpu"):
            raise ValueError("Device must be auto, mps or cpu.")
        self.device = "mps" if requested != "cpu" and torch.backends.mps.is_available() else "cpu"
        self.model_name = model_name
        self.model = YOLO(str(model_path))
        self._lock = Lock()

    def _predict(self, image, confidence, iou):
        # Keep predictor changes and a possible device switch together on shared detectors.
        with self._lock:
            while True:
                try:
                    results = self.model.predict(
                        source=image, conf=confidence, iou=iou, imgsz=IMAGE_SIZE,
                        device=self.device, verbose=False, save=False,
                    )
                    self.device = self.model.predictor.device.type
                    return results[0].cpu(), self.device
                except (RuntimeError, TypeError, ValueError) as error:
                    message = str(error).lower()
                    mps_error = re.search(r"\bmps", message) or "metal performance shaders" in message
                    if self.device != "mps" or not mps_error:
                        raise
                    self.model.predictor = None
                    self.device = "cpu"
                finally:
                    predictor = self.model.predictor
                    if predictor is not None:
                        # Keep the warm model, but release the input and result
                        # buffers owned by Ultralytics after each prediction.
                        predictor.batch = None
                        predictor.results = None
                        predictor.dataset = None
                        predictor.plotted_img = None

    def detect(self, image, confidence=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, *, annotate=True):
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid input image")
        for name, value in (("Confidence", confidence), ("IoU", iou)):
            if not isinstance(value, Real) or not 0 <= value <= 1:
                raise ValueError(f"{name} threshold must be between 0 and 1.")

        start = perf_counter()
        result, device = self._predict(image, confidence, iou)
        elapsed_ms = (perf_counter() - start) * 1000
        detections = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            detections.append({
                "class": result.names[class_id],
                "confidence": float(box.conf.item()),
                "bbox": box.xyxy[0].tolist(),
            })
        return {
            "annotated_image": result.plot() if annotate else None,
            "detections": detections,
            "counts": dict(Counter(item["class"] for item in detections)),
            "total_objects": len(detections),
            "inference_time_ms": elapsed_ms,
            "device": device,
        }

    def detect_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")
        return self.detect(image)
