"""Quality-guided enhancement for 8-bit OpenCV images."""

from time import perf_counter

import numpy as np

from core.enhancement_filters import METHODS
from core.quality_analysis import ImageQualityAnalyzer


MODES = ("original", "auto", "manual")


def automatic_methods(quality):
    issues = quality["issues"]
    selected = []
    if "Low brightness" in issues:
        selected.append("gamma")
    elif "High brightness" in issues:
        selected.append("brightness")
    if "Low contrast" in issues and quality["contrast"] > 0:
        selected.append("clahe")
    if "Blur suspected" in issues and quality["sharpness"] > 0:
        selected.append("sharpen")
    return selected


def validate_methods(mode, methods):
    """Validate a selection and return manual filters in pipeline order."""
    if mode not in MODES:
        raise ValueError(f"Unknown enhancement mode {mode!r}. Choose from {MODES}.")
    if isinstance(methods, str):
        raise ValueError("Pass method names as a sequence, such as ['gamma'].")
    try:
        methods = list(methods)
    except TypeError as error:
        raise ValueError("Expected a sequence of method names.") from error
    if methods and mode != "manual":
        raise ValueError("Select manual mode to specify enhancement methods.")
    for name in methods:
        if not isinstance(name, str) or name not in METHODS:
            raise ValueError(f"Unknown enhancement method {name!r}. Choose from {tuple(METHODS)}.")
    if len(set(methods)) != len(methods):
        raise ValueError("Each enhancement method can be selected only once.")
    return [name for name in METHODS if name in methods]


def apply_methods(image, methods):
    """Apply an ordered selection to BGR pixels while preserving an alpha channel."""
    if not methods:
        return image
    color = image[:, :, :3]
    for name in methods:
        color = METHODS[name](color)
    return np.dstack((color, image[:, :, 3])) if image.shape[2] == 4 else color


def enhance_image(image, mode="auto", methods=()):
    """Return image, quality before/after, applied methods and elapsed milliseconds.

    Input is a uint8 BGR or BGRA array. The caller's pixels are never modified.
    A pass-through returns the original array. Manual selections are applied
    in filter order, and an empty selection passes the image through.
    Timing includes quality analysis and filters, and excludes file I/O.
    """
    selected = validate_methods(mode, methods)
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit (uint8) BGR or BGRA image.")

    start = perf_counter()
    analyzer = ImageQualityAnalyzer()
    before = analyzer.analyze(image)
    applied = automatic_methods(before) if mode == "auto" else selected
    output = apply_methods(image, applied)
    after = analyzer.analyze(output) if applied else before
    return {
        "image": output,
        "before": before,
        "after": after,
        "applied_methods": applied,
        "processing_time_ms": (perf_counter() - start) * 1000,
    }
