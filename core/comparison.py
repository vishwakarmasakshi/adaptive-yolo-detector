"""Compare two inputs with the same model, thresholds and actual device."""

import numpy as np

from config.settings import CONFIDENCE_THRESHOLD, IOU_THRESHOLD


def compare_detections(detector, original, enhanced, confidence=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD):
    original_result = detector.detect(original, confidence=confidence, iou=iou)
    reused = original is enhanced or np.array_equal(original, enhanced)
    if reused:
        enhanced_result = original_result
    else:
        enhanced_result = detector.detect(enhanced, confidence=confidence, iou=iou)
        # A second-frame MPS failure switches this detector to CPU for the session.
        if original_result["device"] != enhanced_result["device"]:
            original_result = detector.detect(original, confidence=confidence, iou=iou)
    return {"original": original_result, "enhanced": enhanced_result, "reused": reused}
