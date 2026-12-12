"""Frame callback and per-session statistics for the browser webcam."""

from copy import deepcopy
from threading import Event, Lock
from time import perf_counter

import av

from config.settings import CONFIDENCE_THRESHOLD, IOU_THRESHOLD
from core.counter import TrackCounter
from core.tracker import VideoTracker
from core.video_processor import FrameEnhancer, draw_detections


class WebcamSession:
    """Process incoming frames without keeping a frame queue or owning a camera."""

    def __init__(self, model_context, model_name, *, enhancement=True, tracking=True,
                 confidence=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, fps=15):
        if not (0 <= confidence <= 1 and 0 <= iou <= 1):
            raise ValueError("Confidence and IoU thresholds must be between 0 and 1.")
        self._model_context = model_context
        self._model_name = model_name
        self._enhancer = FrameEnhancer("auto", ()) if enhancement else None
        self._tracking = tracking
        self._tracker = None
        self._source_fps = fps
        self._confidence = confidence
        self._iou = iou
        self._counter = TrackCounter()
        self._stopped = Event()
        self._frame_lock = Lock()
        self._state_lock = Lock()
        self._started = None
        self._stats = dict(status="waiting", frames=0, fps=0.0, device=None,
                           counts=self._counter.update([], 1), error=None)

    def snapshot(self):
        with self._state_lock:
            return deepcopy(self._stats)

    def _release_if_idle(self):
        # An in-flight callback releases these resources in its finally block.
        if self._frame_lock.acquire(blocking=False):
            try:
                self._model_context = self._tracker = self._counter = self._enhancer = None
            finally:
                self._frame_lock.release()

    def _finish(self, status, error=None):
        with self._state_lock:
            if not self._stopped.is_set():
                self._stopped.set()
                self._stats.update(status=status, error=error)
        self._release_if_idle()

    def close(self):
        """Stop accepting frames immediately, including while inference is busy."""
        self._finish("stopped")

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Return an annotated frame in the sender's time base."""
        if self._stopped.is_set() or not self._frame_lock.acquire(blocking=False):
            return frame
        try:
            if self._stopped.is_set():
                return frame
            if self._started is None:
                self._started = perf_counter()
            image = frame.to_ndarray(format="bgr24")
            if self._enhancer is not None:
                image, _, _ = self._enhancer.process(image)
            threshold = min(self._confidence, 0.10) if self._tracking else self._confidence
            with self._model_context(self._model_name, cancelled=self._stopped.is_set) as detector:
                if self._stopped.is_set():
                    return frame
                result = detector.detect(image, confidence=threshold, iou=self._iou, annotate=False)
            if self._stopped.is_set():
                return frame

            detections = result["detections"]
            if self._tracking:
                if self._tracker is None:
                    self._tracker = VideoTracker(self._source_fps)
                detections = self._tracker.update(detections, image)
            visible = [item for item in detections if item["confidence"] >= self._confidence]
            counts = self._counter.update(visible, image.shape[0])
            annotated = draw_detections(image, visible) if visible else image
            output = av.VideoFrame.from_ndarray(annotated, format="bgr24")
            output.pts = frame.pts
            if frame.time_base is not None:
                output.time_base = frame.time_base
            with self._state_lock:
                if self._stopped.is_set():
                    return frame
                frames = self._stats["frames"] + 1
                self._stats.update(status="live", frames=frames,
                                   fps=frames / max(perf_counter() - self._started, 1e-9),
                                   counts=counts, device=result["device"])
            return output
        except Exception as error:
            reason = str(error) or type(error).__name__
            if isinstance(error, MemoryError):
                reason = "Insufficient memory to process a camera frame."
            self._finish("error", reason)
            return frame
        finally:
            self._frame_lock.release()
            if self._stopped.is_set():
                self._release_if_idle()
