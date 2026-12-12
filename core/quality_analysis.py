import cv2
import numpy as np

from config.settings import (
    LOW_BRIGHTNESS_THRESHOLD,
    HIGH_BRIGHTNESS_THRESHOLD,
    LOW_CONTRAST_THRESHOLD,
    BLUR_THRESHOLD
)


class ImageQualityAnalyzer:
    """Measure grayscale intensity, standard deviation and Laplacian variance.

    Input is an OpenCV BGR or BGRA image. Thresholds in config/settings.py
    use the same intensity scale as the input; the defaults target 8-bit images.
    """

    def analyze(self, image):
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid input image: expected a non-empty NumPy array")
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("Invalid input image: expected BGR or BGRA channels")
        if image.dtype not in (np.uint8, np.uint16):
            raise ValueError("Invalid input image: expected uint8 or uint16 pixels")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        issues = []

        if brightness < LOW_BRIGHTNESS_THRESHOLD:
            issues.append("Low brightness")

        elif brightness > HIGH_BRIGHTNESS_THRESHOLD:
            issues.append("High brightness")

        if contrast < LOW_CONTRAST_THRESHOLD:
            issues.append("Low contrast")

        if sharpness < BLUR_THRESHOLD:
            issues.append("Blur suspected")

        return {
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "sharpness": round(sharpness, 2),
            "issues": issues,
            "quality": "Poor" if issues else "Good",
            "enhancement_required": bool(issues)
        }
