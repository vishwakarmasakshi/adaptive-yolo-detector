import cv2
import numpy as np
import pytest

from core.enhancement import enhance_image
from core.quality_analysis import ImageQualityAnalyzer


def checkerboard():
    y, x = np.indices((128, 128))
    gray = np.where((x // 16 + y // 16) % 2, 200, 50).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def textured_patch(low, high):
    gray = np.random.default_rng(42).integers(low, high, (128, 128), dtype=np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("mode", ["original", "auto", "manual"])
def test_passthrough_is_pixel_exact(mode):
    image = checkerboard() if mode == "auto" else textured_patch(20, 40)
    original = image.copy()
    result = enhance_image(image, mode=mode)

    np.testing.assert_array_equal(result["image"], original)
    assert result["applied_methods"] == []
    assert result["before"] == result["after"] == ImageQualityAnalyzer().analyze(original)
    assert result["processing_time_ms"] >= 0


@pytest.mark.parametrize(
    ("low", "high", "exposure"),
    [(20, 40, "gamma"), (215, 235, "brightness")],
)
def test_auto_combines_exposure_and_contrast(low, high, exposure):
    image = textured_patch(low, high)
    original = image.copy()
    result = enhance_image(image)
    before, after = result["before"], result["after"]

    assert result["applied_methods"] == [exposure, "clahe"]
    assert after["contrast"] > before["contrast"]
    if exposure == "gamma":
        assert after["brightness"] > before["brightness"]
    else:
        assert after["brightness"] < before["brightness"]
    np.testing.assert_array_equal(image, original)
    assert before == ImageQualityAnalyzer().analyze(original)
    assert after == ImageQualityAnalyzer().analyze(result["image"])
    assert result["processing_time_ms"] >= 0


def test_auto_sharpens_soft_edges():
    image = cv2.GaussianBlur(checkerboard(), (0, 0), sigmaX=1.6)
    result = enhance_image(image)

    assert result["before"]["issues"] == ["Blur suspected"]
    assert result["applied_methods"] == ["sharpen"]
    assert result["after"]["sharpness"] > result["before"]["sharpness"]


def test_auto_skips_contrast_boost_and_sharpening_on_uniform_input():
    result = enhance_image(np.full((48, 48, 3), 127, dtype=np.uint8))
    assert result["applied_methods"] == []
    assert np.all(result["image"] == 127)


@pytest.mark.parametrize(
    ("method", "low", "high", "metric", "direction"),
    [
        ("gamma", 20, 40, "brightness", 1),
        ("brightness", 215, 235, "brightness", -1),
        ("clahe", 115, 135, "contrast", 1),
        ("dehaze", 160, 208, "contrast", 1),
        ("denoise", 110, 146, "contrast", -1),
    ],
)
def test_manual_filter_changes_target_measurement(method, low, high, metric, direction):
    image = textured_patch(low, high)
    result = enhance_image(image, mode="manual", methods=[method])

    assert result["applied_methods"] == [method]
    assert result["image"].dtype == np.uint8
    assert result["image"].shape == image.shape
    assert direction * (result["after"][metric] - result["before"][metric]) > 0


def test_manual_bgra_preserves_alpha_and_orders_selected_methods():
    color = textured_patch(20, 40)
    alpha = np.tile(np.arange(color.shape[1], dtype=np.uint8), (color.shape[0], 1))
    bgra = np.dstack((color, alpha))
    original = bgra.copy()
    result = enhance_image(bgra, mode="manual", methods=["clahe", "gamma"])
    color_result = enhance_image(color, mode="manual", methods=["gamma", "clahe"])

    assert result["applied_methods"] == ["gamma", "clahe"]
    np.testing.assert_array_equal(result["image"][:, :, :3], color_result["image"])
    np.testing.assert_array_equal(result["image"][:, :, 3], alpha)
    np.testing.assert_array_equal(bgra, original)


@pytest.mark.parametrize(
    ("mode", "methods"),
    [
        ("unknown", ()),
        ("manual", ("bogus",)),
        ("manual", ("clahe", "clahe")),
        ("auto", ("gamma",)),
        ("original", ("sharpen",)),
    ],
)
def test_invalid_selection_raises(mode, methods):
    with pytest.raises(ValueError):
        enhance_image(checkerboard(), mode=mode, methods=methods)


@pytest.mark.parametrize(
    "image",
    [None, np.empty((0, 8, 3), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8),
     np.zeros((2, 2, 3), dtype=np.uint16)],
)
def test_invalid_filter_input_raises(image):
    with pytest.raises(ValueError):
        enhance_image(image)
