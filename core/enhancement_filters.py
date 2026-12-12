"""OpenCV enhancement filters for 8-bit BGR images."""

import cv2
import numpy as np


def denoise(image):
    """Smooth nearby, similarly colored pixels while retaining strong edges."""
    return cv2.bilateralFilter(image, d=5, sigmaColor=40, sigmaSpace=3)


def gamma(image):
    """Lift dark tones with a power-law curve that preserves black and white."""
    levels = np.arange(256, dtype=np.float32) / 255
    table = np.rint(255 * levels**0.6).astype(np.uint8)
    return cv2.LUT(image, table)


def brightness(image):
    """Reduce bright tones by 40 levels, tapering the adjustment in shadows."""
    levels = np.arange(256, dtype=np.float32)
    correction = 40 * np.minimum(levels / 120, 1)
    return cv2.LUT(image, np.rint(levels - correction).astype(np.uint8))


def dehaze(image):
    """Reduce a uniform pale veil with a bounded, global airlight correction."""
    # A raised black level across all three channels suggests a uniform veil.
    dark_channel = image[::4, ::4].min(axis=2)
    veil = min(80.0, 0.5 * np.percentile(dark_channel, 5))
    levels = np.arange(256, dtype=np.float32)
    restored = (levels - veil) / (1 - veil / 255)
    table = np.rint(np.clip(restored, 0, 255)).astype(np.uint8)
    return cv2.LUT(image, table)


def clahe(image):
    """Apply limited local contrast enhancement to luminance."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    luminance = ycrcb[:, :, 0]
    if np.min(luminance) == np.max(luminance):
        return image.copy()
    height, width = luminance.shape
    grid = (max(1, min(8, width // 32)), max(1, min(8, height // 32)))
    equalizer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=grid)
    equalized = equalizer.apply(luminance)
    # Bound the luminance change even in tiles containing very few levels.
    lower = cv2.subtract(luminance, 48)
    upper = cv2.add(luminance, 48)
    equalized = cv2.min(cv2.max(equalized, lower), upper)
    ycrcb[:, :, 0] = cv2.addWeighted(luminance, 0.25, equalized, 0.75, 0)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def sharpen(image):
    """Boost local detail with a mild unsharp mask."""
    smooth = cv2.GaussianBlur(image, (0, 0), sigmaX=1.4)
    return cv2.addWeighted(image, 1.6, smooth, -0.6, 0)


# Apply noise reduction before tone changes, then finish with local detail.
METHODS = {
    "denoise": denoise,
    "gamma": gamma,
    "brightness": brightness,
    "dehaze": dehaze,
    "clahe": clahe,
    "sharpen": sharpen,
}
