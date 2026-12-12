import numpy as np
import pytest

from core.tracker import VideoTracker


FRAME = np.zeros((100, 160, 3), np.uint8)


def car(x, confidence=0.9):
    return {"class": "car", "bbox": [x, 20, x + 30, 60], "confidence": confidence}


def test_tracks_keep_ids_in_detection_order_including_low_confidence_matches():
    tracker = VideoTracker(25)
    first = tracker.update([car(10), car(90)], FRAME)
    first_ids = [row["track_id"] for row in first]
    assert len(set(first_ids)) == 2
    assert None not in first_ids

    following = [car(92, 0.2), car(130, 0.04), car(12)]
    tracked = tracker.update(following, FRAME)
    assert [row["track_id"] for row in tracked] == [first_ids[1], None, first_ids[0]]
    assert [row["bbox"] for row in tracked] == [row["bbox"] for row in following]
    assert all("track_id" not in row for row in following)


def test_empty_frames_and_reset_between_sources():
    tracker = VideoTracker(30)
    first = tracker.update([car(10)], FRAME)[0]["track_id"]
    assert tracker.update([], FRAME) == []
    assert tracker.update([car(12)], FRAME)[0]["track_id"] == first
    tracker.reset()
    assert tracker.update([car(95)], FRAME)[0]["track_id"] == 1


def test_track_ids_belong_to_each_video():
    first, second = VideoTracker(30), VideoTracker(15)
    assert first.update([car(8), car(70)], FRAME)[1]["track_id"] == 2
    assert second.update([car(100)], FRAME)[0]["track_id"] == 1
    assert first.update([car(70)], FRAME)[0]["track_id"] == 2


@pytest.mark.parametrize("fps", [0, float("nan")])
def test_invalid_fps(fps):
    with pytest.raises(ValueError, match="frame rate"):
        VideoTracker(fps)
