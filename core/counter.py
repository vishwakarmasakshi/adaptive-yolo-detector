"""Count visible detections, unique assigned IDs and horizontal line crossings."""

from collections import Counter


class TrackCounter:
    def __init__(self, line_position=None):
        if line_position is not None and not 0 <= line_position <= 1:
            raise ValueError("Line position must be a fraction between 0 and 1.")
        self.line_position = line_position
        self.reset()

    def reset(self):
        self._classes = {}
        self._unique_by_class = Counter()
        self._last_side = {}
        self._crossed = set()
        self._crossings_by_class = Counter()

    def update(self, detections, frame_height):
        """Count each confirmed ID once and assign it the class first observed.

        A crossing requires the box center on opposite sides of the optional
        line in successive observations. A center exactly on the line retains
        the last known side. Each ID contributes at most one crossing.
        """
        if frame_height <= 0:
            raise ValueError("Frame height must be positive.")
        line_y = None if self.line_position is None else round((frame_height - 1) * self.line_position)
        visible_by_class = Counter()
        observed_ids = set()
        for item in detections:
            name = item["class"]
            visible_by_class[name] += 1
            track_id = item.get("track_id")
            if track_id is None or track_id in observed_ids:
                continue
            observed_ids.add(track_id)
            if track_id not in self._classes:
                self._classes[track_id] = name
                self._unique_by_class[name] += 1

            if line_y is None or track_id in self._crossed:
                continue
            _, top, _, bottom = item["bbox"]
            center_y = (top + bottom) / 2
            if center_y == line_y:
                continue
            side = center_y > line_y
            if track_id in self._last_side and self._last_side[track_id] != side:
                self._crossed.add(track_id)
                self._crossings_by_class[self._classes[track_id]] += 1
            self._last_side[track_id] = side

        return {
            "visible": sum(visible_by_class.values()),
            "visible_by_class": dict(visible_by_class),
            "unique": len(self._classes),
            "unique_by_class": dict(self._unique_by_class),
            "crossings": len(self._crossed),
            "crossings_by_class": dict(self._crossings_by_class),
        }
