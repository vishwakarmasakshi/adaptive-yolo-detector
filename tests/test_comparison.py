from unittest.mock import Mock

import numpy as np

from core.comparison import compare_detections


def test_equal_pixels_reuse_prediction():
    image = np.zeros((4, 4, 3), np.uint8)
    detector = Mock()
    result = compare_detections(detector, image, image.copy(), 0.4, 0.5)
    assert result["reused"] is True
    assert result["enhanced"] is result["original"]
    detector.detect.assert_called_once_with(image, confidence=0.4, iou=0.5)


def test_same_settings_on_both_images():
    image = np.zeros((4, 4, 3), np.uint8)
    enhanced = image + 1
    detector = Mock()
    results = [{"device": "cpu", "counts": {}}, {"device": "cpu", "counts": {"car": 1}}]
    detector.detect.side_effect = results
    comparison = compare_detections(detector, image, enhanced, 0.3, 0.7)
    assert comparison == {"original": results[0], "enhanced": results[1], "reused": False}
    first, second = detector.detect.call_args_list
    assert first.args[0] is image
    assert second.args[0] is enhanced
    assert first.kwargs == second.kwargs == {"confidence": 0.3, "iou": 0.7}


def test_second_image_fallback_reruns_first_on_cpu():
    image = np.zeros((4, 4, 3), np.uint8)
    detector = Mock()
    results = [{"device": "mps"}, {"device": "cpu"}, {"device": "cpu"}]
    detector.detect.side_effect = results
    comparison = compare_detections(detector, image, image + 1)
    assert comparison["original"] is results[2]
    assert comparison["enhanced"] is results[1]
    assert detector.detect.call_args_list[-1].args[0] is image
