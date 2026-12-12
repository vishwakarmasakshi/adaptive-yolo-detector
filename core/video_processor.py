"""Sequential recorded-video detection, enhancement, tracking and counting."""

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from core.counter import TrackCounter
from core.enhancement import METHODS, apply_methods, automatic_methods, validate_methods
from core.quality_analysis import ImageQualityAnalyzer


class FrameEnhancer:
    """Require three consecutive frames before switching an automatic filter."""

    def __init__(self, mode, methods):
        self.manual = validate_methods(mode, methods)
        self.mode = mode
        self.analyzer = ImageQualityAnalyzer()
        self.active = None
        self.streaks = dict.fromkeys(METHODS, 0)

    def process(self, frame):
        quality = self.analyzer.analyze(frame)
        selected = self.manual
        if self.mode == "auto":
            requested = set(automatic_methods(quality))
            if self.active is None:
                self.active = requested.copy()
            for name in METHODS:
                if (name in requested) == (name in self.active):
                    self.streaks[name] = 0
                else:
                    self.streaks[name] += 1
                    if self.streaks[name] == 3:
                        self.active.symmetric_difference_update((name,))
                        self.streaks[name] = 0
            selected = [name for name in METHODS if name in self.active]
        return apply_methods(frame, selected), quality, selected


def validate_video_header(suffix, header):
    """Check the local file or upload matches its supported container."""
    if suffix not in {".avi", ".mp4", ".mov"}:
        raise ValueError("Choose an MP4, AVI or MOV file.")
    if not header:
        raise ValueError("The uploaded video is empty.")
    if suffix == ".avi":
        recognized = header[:4] == b"RIFF" and header[8:12] in (b"AVI ", b"AVIX")
    else:
        recognized = header[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot")
    if not recognized:
        raise ValueError("The file header does not match its video format. Check the file and try again.")


def _check_input(source):
    if not source.is_file():
        raise FileNotFoundError(f"Video file is missing: {source.name}")
    with source.open("rb") as stream:
        validate_video_header(source.suffix.lower(), stream.read(12))


def _verify_mp4(path, frames, size):
    reader = cv2.VideoCapture(str(path))
    try:
        ok, first = reader.read()
        stored_count = reader.get(cv2.CAP_PROP_FRAME_COUNT)
        if not ok or first.shape[1::-1] != size or round(stored_count) != frames:
            raise OSError("The video encoder failed to write a complete, readable MP4.")
    finally:
        reader.release()


def _open_writer(directory, fps, first_frame):
    height, width = first_frame.shape[:2]
    size = (width + width % 2, height + height % 2)
    probe_frame = cv2.copyMakeBorder(first_frame, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
    probe_path = directory / "codec_probe.mp4"
    output_path = directory / "annotated.mp4"
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        # Some macOS backends report an open writer even when the encoder is unavailable.
        probe_path.unlink(missing_ok=True)
        probe = cv2.VideoWriter(str(probe_path), fourcc, fps, size)
        try:
            if not probe.isOpened():
                continue
            probe.write(probe_frame)
        finally:
            probe.release()
        try:
            _verify_mp4(probe_path, 1, size)
        except (cv2.error, OSError, ValueError):
            continue
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
        if writer.isOpened():
            return writer, output_path, size, codec
        writer.release()
    raise OSError("OpenCV could not start an H.264 or MPEG-4 video encoder.")


def draw_detections(frame, detections, line_position=None):
    """Overlay boxes, confidences, available track IDs and an optional line."""
    image = frame.copy()
    height, width = image.shape[:2]
    thickness = max(1, round(min(width, height) / 350))
    scale = max(0.4, min(1.2, width / 1300))
    if line_position is not None:
        y = round(line_position * (height - 1))
        cv2.line(image, (0, y), (width - 1, y), (0, 190, 255), thickness)
    for item in detections:
        x1, y1, x2, y2 = (round(float(v)) for v in item["bbox"])
        label = f"{item['class']} {item['confidence']:.2f}"
        if item.get("track_id") is not None:
            label += f" #{item['track_id']}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (70, 210, 100), thickness)
        baseline = (max(0, x1), min(height - 1, max(round(18 * scale + 3), y1 - 3)))
        cv2.putText(image, label, baseline, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, label, baseline, cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return image


def process_video(source, output, detector, *, mode="auto", methods=(), tracking=True,
                  line_position=None, confidence=0.25, iou=0.45, on_progress=None, cancelled=None):
    """Write a silent annotated MP4. Publish it only after encoding succeeds.

    The callback receives snapshots on the first frame, at most four times per
    second thereafter, and at completion. Cancellation is checked between
    frames. Each call owns its counters, smoothing state and optional tracker.
    """
    source, output = Path(source), Path(output)
    _check_input(source)
    if output.suffix.lower() != ".mp4":
        raise ValueError("Choose an .mp4 output path.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if line_position is not None and not tracking:
        raise ValueError("Line crossing counts require tracking.")
    if not (0 <= confidence <= 1 and 0 <= iou <= 1):
        raise ValueError("Confidence and IoU thresholds must be between 0 and 1.")
    enhancer = FrameEnhancer(mode, methods)
    counter = TrackCounter(line_position)
    stats = dict(frames_processed=0, total_frames=0, elapsed_seconds=0.0, processing_fps=0.0,
                 counts=counter.update([], 1), quality={}, applied_methods=[], device=None,
                 cancelled=False, browser_compatible=False, codec=None)
    start = perf_counter()

    def report():
        elapsed = perf_counter() - start
        stats.update(elapsed_seconds=elapsed, processing_fps=stats["frames_processed"] / max(elapsed, 1e-9))
        if on_progress is not None:
            on_progress(stats.copy())

    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError("OpenCV could not open this video. Check the file and its codec.")
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        stats["total_frames"] = round(reported) if math.isfinite(reported) and reported > 0 else 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        stats["source_fps"] = fps
        if cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 16_000_000:
            raise ValueError("Resize the video to 16 megapixels per frame or fewer.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("The video contains no decodable frames.")
        height, width = frame.shape[:2]
        if width * height > 16_000_000:
            raise ValueError("Resize the video to 16 megapixels per frame or fewer.")
        tracker = None
        if tracking:
            from core.tracker import VideoTracker
            tracker = VideoTracker(fps)
        detection_threshold = min(confidence, 0.10) if tracking else confidence
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            writer, staged, size, codec = _open_writer(Path(staging), fps, frame)
            stats.update(codec=codec, browser_compatible=(codec == "avc1"))
            try:
                last_report = start
                while ok and not (cancelled and cancelled()):
                    if frame.shape[:2] != (height, width):
                        raise ValueError("The video changes frame dimensions during playback.")
                    enhanced, quality, applied = enhancer.process(frame)
                    result = detector.detect(enhanced, confidence=detection_threshold, iou=iou, annotate=False)
                    detections = result["detections"]
                    if tracker is not None:
                        detections = tracker.update(detections, enhanced)
                    visible = [item for item in detections if item["confidence"] >= confidence]
                    counts = counter.update(visible, height)
                    image = draw_detections(enhanced, visible, line_position)
                    if size != (width, height):
                        image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE)
                    writer.write(image)
                    stats.update(frames_processed=stats["frames_processed"] + 1, counts=counts,
                                 quality=quality, applied_methods=applied, device=result.get("device"))
                    if stats["frames_processed"] == 1 or perf_counter() - last_report >= 0.25:
                        report()
                        last_report = perf_counter()
                    ok, frame = cap.read()
            finally:
                writer.release()
            if cancelled and cancelled():
                stats["cancelled"] = True
            else:
                frames = stats["frames_processed"]
                total = stats["total_frames"]
                # Frame count is container metadata and can differ slightly from decoded length.
                if total - frames > round(total * 0.02):
                    raise ValueError(f"Decoding stopped after {frames} of {total} reported frames. The video may be damaged.")
                _verify_mp4(staged, frames, size)
                os.link(staged, output)
    finally:
        cap.release()
    report()
    return stats
