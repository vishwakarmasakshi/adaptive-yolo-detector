"""Associate detections across frames using one ByteTrack instance per video."""

from math import isfinite
from types import SimpleNamespace

import numpy as np


CLASS_IDS = {
    "person": 0, "car": 1, "truck": 2, "motorcycle": 3, "bus": 4, "bike": 5,
}


class VideoTracker:
    def __init__(self, fps):
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Tracking requires a positive frame rate.")

        # Preflight the optional tracker dependency so Ultralytics can stay offline.
        try:
            import lap
        except ImportError as error:
            raise RuntimeError("ByteTrack requires lap. Install the project requirements.") from error
        if not getattr(lap, "__version__", None):
            raise RuntimeError("ByteTrack could not load lap. Check the project environment.")

        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import ROOT, YAML

        config = SimpleNamespace(**YAML.load(ROOT / "cfg" / "trackers" / "bytetrack.yaml"))
        # The packaged lost-track buffer is specified in frames at 30 FPS.
        config.track_buffer = max(1, round(config.track_buffer * fps / 30))
        self._tracker = BYTETracker(config)

    def update(self, detections, frame):
        """Return every visible detection, with its current track ID when assigned."""
        from ultralytics.engine.results import Boxes

        rows = [[*item["bbox"], item["confidence"], CLASS_IDS[item["class"]]] for item in detections]
        boxes = Boxes(np.asarray(rows, dtype=np.float32).reshape(-1, 6), frame.shape[:2])
        tracks = self._tracker.update(boxes, frame)
        observations = [dict(item, track_id=None) for item in detections]
        # For xyxy boxes, ByteTrack returns columns [x1,y1,x2,y2,id,score,class,input_index].
        for track in tracks:
            observations[int(track[-1])]["track_id"] = int(track[4])
        return observations

    def reset(self):
        self._tracker.reset()
