import pytest

from core.counter import TrackCounter


def obj(track_id, center, name="person"):
    return {"track_id": track_id, "class": name, "bbox": [5, center - 5, 15, center + 5]}


def test_visible_and_cumulative_counts_handle_repeated_and_unassigned_ids():
    counter = TrackCounter()
    first = counter.update([obj(5, 20), obj(None, 70, "car")], 101)
    assert first == {
        "visible": 2, "visible_by_class": {"person": 1, "car": 1},
        "unique": 1, "unique_by_class": {"person": 1}, "crossings": 0, "crossings_by_class": {},
    }
    second = counter.update([obj(5, 25), obj(5, 25), obj(6, 55, "car")], 101)
    assert second["visible"] == 3
    assert second["unique"] == 2
    assert second["unique_by_class"] == {"person": 1, "car": 1}
    assert first["unique_by_class"] == {"person": 1}
    empty = counter.update([], 101)
    assert empty["visible"] == 0 and empty["unique"] == 2


def test_crossings_count_both_directions_once_and_tolerate_centers_on_the_line():
    counter = TrackCounter(0.5)
    counter.update([obj(1, 35), obj(2, 60, "car")], 101)
    assert counter.update([obj(1, 50), obj(2, 50, "car")], 101)["crossings"] == 0
    crossing = counter.update([obj(1, 65), obj(2, 40, "truck")], 101)
    assert crossing["crossings"] == 2
    assert crossing["crossings_by_class"] == {"person": 1, "car": 1}
    assert crossing["visible_by_class"] == {"person": 1, "truck": 1}
    recrossing = counter.update([obj(1, 30), obj(2, 60, "car")], 101)
    assert recrossing["crossings"] == 2
    counter.reset()
    new_clip = counter.update([obj(1, 80)], 101)
    assert new_clip["unique"] == 1 and new_clip["crossings"] == 0


def test_detections_without_tracking_count_only_as_visible():
    detection = {"class": "bike", "bbox": [0, 0, 12, 12]}
    result = TrackCounter().update([detection], 100)
    assert result["visible_by_class"] == {"bike": 1}
    assert result["unique"] == result["crossings"] == 0


def test_duplicate_id_in_one_frame_cannot_create_a_crossing():
    counter = TrackCounter(0.5)
    result = counter.update([obj(8, 35), obj(8, 65)], 101)
    assert (result["visible"], result["unique"], result["crossings"]) == (2, 1, 0)


def test_invalid_line_position_and_frame_height():
    with pytest.raises(ValueError, match="Line position"):
        TrackCounter(1.1)
    with pytest.raises(ValueError, match="Frame height"):
        TrackCounter(0.5).update([], 0)
