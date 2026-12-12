import numpy as np
import pytest

from core.quality_analysis import ImageQualityAnalyzer


def test_measurements_on_known_checkerboard():
    gray = np.array([[64, 192], [192, 64]], dtype=np.uint8)
    image = np.repeat(gray[:, :, None], 3, axis=2)

    assert ImageQualityAnalyzer().analyze(image) == {
        "brightness": 128.0,
        "contrast": 64.0,
        "sharpness": 512.0**2,
        "issues": [],
        "quality": "Good",
        "enhancement_required": False,
    }


@pytest.mark.parametrize("channels", [3, 4])
def test_bgr_luminance_and_simultaneous_issues(channels):
    image = np.zeros((3, 3, channels), dtype=np.uint8)
    image[:, :, 0] = 255

    result = ImageQualityAnalyzer().analyze(image)

    assert result["brightness"] == 29.0
    assert result["contrast"] == result["sharpness"] == 0
    assert result["issues"] == ["Low brightness", "Low contrast", "Blur suspected"]
    assert result["quality"] == "Poor"
    assert result["enhancement_required"] is True


@pytest.mark.parametrize(
    "level,brightness_issues",
    [(59, ["Low brightness"]), (60, []), (200, []), (201, ["High brightness"])],
)
def test_brightness_boundaries(level, brightness_issues):
    image = np.full((4, 4, 3), level, dtype=np.uint8)
    assert ImageQualityAnalyzer().analyze(image)["issues"] == [
        *brightness_issues, "Low contrast", "Blur suspected"
    ]


@pytest.mark.parametrize(
    "first,second,metric,threshold,issue",
    [
        (65, 135, "contrast", 35, "Low contrast"),
        (110, 115, "sharpness", 100, "Blur suspected"),
    ],
)
def test_value_exactly_at_contrast_or_blur_threshold(first, second, metric, threshold, issue):
    gray = np.tile(np.array([first, second], dtype=np.uint8), (4, 4))
    image = np.repeat(gray[:, :, None], 3, axis=2)
    result = ImageQualityAnalyzer().analyze(image)

    assert result[metric] == threshold
    assert issue not in result["issues"]


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        "sample.jpg",
        np.empty((0, 8, 3), dtype=np.uint8),
        np.zeros((2, 2, 2), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.float32),
    ],
)
def test_invalid_image_raises_value_error(invalid):
    with pytest.raises(ValueError, match="Invalid input image"):
        ImageQualityAnalyzer().analyze(invalid)
