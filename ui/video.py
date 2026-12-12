"""Streamlit page for recorded video detection, tracking and counting."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread

import streamlit as st

from config.settings import CONFIDENCE_THRESHOLD, DATA_DIR, IOU_THRESHOLD, MODEL_PATHS
from core.video_processor import validate_video_header


DEMO = DATA_DIR / "videos" / "phase4_demo.mp4"
UPLOAD_MIB = 100
VIDEO_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
FILTERS = {
    "denoise": "Noise reduction", "gamma": "Gamma correction", "brightness": "Brightness correction",
    "dehaze": "Basic dehazing", "clahe": "CLAHE", "sharpen": "Sharpening",
}


class VideoJob:
    """A single background run with its own files and cancellation signal."""

    def __init__(self, source, signature, model_context, model, options):
        self.signature = signature
        self.options = options
        self.stop = Event()
        self.done = Event()
        self.lock = Lock()
        self.stats = {}
        self.error = None
        self.released = False
        self.directory = TemporaryDirectory(prefix="adaptive-yolo-video-")
        self.output = Path(self.directory.name) / "annotated.mp4"
        try:
            if isinstance(source, Path):
                path = source
            else:
                path = self.output.with_name("input" + Path(source.name).suffix.lower())
                with path.open("wb") as target:
                    target.write(source.getbuffer())
            Thread(target=self._run, args=(path, model_context, model),
                   name="adaptive-yolo-video", daemon=True).start()
        except BaseException:
            self.directory.cleanup()
            raise

    def _run(self, path, model_context, model):
        try:
            from core.video_processor import process_video

            with model_context(model, cancelled=self.stop.is_set) as detector:
                if self.stop.is_set():
                    return
                result = process_video(path, self.output, detector, **self.options,
                                       on_progress=self._progress, cancelled=self.stop.is_set)
            self._progress(result)
        except InterruptedError as error:
            if not self.stop.is_set():
                self.error = str(error)
        except MemoryError:
            self.error = "Available memory was exhausted. Try a smaller clip or the YOLOv8n model."
        except Exception as error:
            self.error = str(error) or type(error).__name__
        finally:
            with self.lock:
                self.done.set()
                if self.released:
                    self.directory.cleanup()

    def _progress(self, stats):
        with self.lock:
            self.stats = deepcopy(stats)

    def snapshot(self):
        with self.lock:
            return self.stats

    def release(self):
        self.stop.set()
        with self.lock:
            self.released = True
            if self.done.is_set():
                self.directory.cleanup()


def _release_job(session):
    job = session.pop("job", None)
    if job is not None:
        job.release()


@st.cache_resource(scope="session", on_release=_release_job, show_spinner=False)
def _video_session():
    return {}


def leave_video_page():
    session = st.session_state.pop("_video_session", None)
    if session is not None:
        _release_job(session)


def _source(busy):
    choices = ["Demo clip", "Upload a video"] if DEMO.is_file() else ["Upload a video"]
    selected = st.selectbox("Video source", choices, disabled=busy)
    if selected == "Demo clip":
        st.caption("Synthetic pan and exposure changes from the project sample.")
        return DEMO, ("demo", DEMO.stat().st_mtime_ns)
    upload = st.file_uploader("Upload an MP4, AVI or MOV", type=["mp4", "avi", "mov"],
                              max_upload_size=UPLOAD_MIB, disabled=busy)
    if upload is None:
        return None, None
    suffix = Path(upload.name).suffix.lower()
    if suffix not in VIDEO_TYPES or not 0 < upload.size <= UPLOAD_MIB * 1024**2:
        raise ValueError("Choose a nonempty MP4, AVI or MOV video up to 100 MiB.")
    validate_video_header(suffix, bytes(upload.getbuffer()[:12]))
    return upload, (upload.file_id, upload.name)


def _settings(busy):
    a, b, c = st.columns(3)
    model = a.selectbox("Video model", list(MODEL_PATHS), disabled=busy)
    confidence = b.slider("Video confidence threshold", 0.0, 1.0, CONFIDENCE_THRESHOLD, 0.01, disabled=busy)
    iou = c.slider("Video IoU threshold", 0.0, 1.0, IOU_THRESHOLD, 0.01, disabled=busy)
    modes = {"Automatic": "auto", "Original": "original", "Manual": "manual"}
    mode = modes[st.radio("Video enhancement mode", list(modes), horizontal=True, disabled=busy)]
    methods = ()
    if mode == "manual":
        methods = tuple(st.multiselect("Video enhancement methods", list(FILTERS), format_func=FILTERS.get,
                                       disabled=busy))
    tracking = st.checkbox("Track objects with ByteTrack", value=True, disabled=busy)
    line = None
    if tracking and st.checkbox("Count crossings of a horizontal line", disabled=busy):
        line = st.slider("Line position (% from top)", 5, 95, 50, disabled=busy) / 100
    return model, dict(confidence=confidence, iou=iou, mode=mode, methods=methods,
                       tracking=tracking, line_position=line)


def _metrics(job, stats):
    frames = stats.get("frames_processed", 0)
    total = stats.get("total_frames")
    if total:
        st.progress(min(1.0, frames / total), text=f"{frames} of approximately {total} frames")
    a, b, c = st.columns(3)
    a.metric("Frames processed", frames)
    b.metric("Processing FPS", f"{stats.get('processing_fps', 0):.1f}")
    c.metric("Processing time", f"{stats.get('elapsed_seconds', 0):.1f} s")
    if "counts" not in stats:
        return
    counts = stats["counts"]
    columns = [("Current frame", "visible", "visible_by_class")]
    if job.options["tracking"]:
        columns.append(("Unique track IDs", "unique", "unique_by_class"))
    if job.options["line_position"] is not None:
        columns.append(("Tracks crossing line", "crossings", "crossings_by_class"))
    classes = sorted({name for _, _, key in columns for name in counts[key]})
    rows = [{"Class": name, **{label: counts[key].get(name, 0) for label, _, key in columns}}
            for name in classes]
    rows.append({"Class": "Total", **{label: counts[key] for label, key, _ in columns}})
    st.table(rows, hide_index=True)


@st.fragment(run_every=0.5)
def _poll(job):
    if job.done.is_set():
        st.rerun()
    stats = job.snapshot()
    st.button("Cancel processing", on_click=job.stop.set, disabled=job.stop.is_set())
    if job.stop.is_set():
        st.caption("Stopping after the current frame.")
    if not stats:
        st.info("Preparing the detector and video.")
    _metrics(job, stats)


def render_video_page(model_context):
    st.title("Video Detection")
    st.write("Process a recorded clip frame by frame and download the annotated result.")
    session = _video_session()
    st.session_state["_video_session"] = session
    job = session.get("job")
    busy = job is not None and not job.done.is_set()
    with st.container(border=True):
        try:
            source, source_id = _source(busy)
        except (ValueError, OSError) as error:
            _release_job(session)
            st.error(str(error))
            return
        model, options = _settings(busy)
        signature = (source_id, model, tuple(options.items()))
        if job is not None and job.signature != signature:
            _release_job(session)
            job = None
        if st.button("Process video", type="primary", disabled=source is None or busy):
            _release_job(session)
            try:
                session["job"] = VideoJob(source, signature, model_context, model, options)
            except (OSError, MemoryError, RuntimeError) as error:
                st.error(f"Could not start video processing. {error}")
                return
            st.rerun()
    if source is None:
        return
    name = Path(source.name)
    stats = job.snapshot() if job else {}
    complete = False
    if job is not None:
        st.subheader("Processing results")
        if busy:
            _poll(job)
        else:
            _metrics(job, stats)
            if job.error:
                st.error(f"Video processing failed. {job.error}")
            elif stats.get("cancelled") or not stats:
                st.info("Processing cancelled.")
            elif job.output.is_file():
                complete = True
            else:
                st.error("The processed video could not be found. Process the clip again.")
    columns = st.columns(2) if complete else [st.container()]
    with columns[0]:
        st.subheader("Original video")
        st.video(str(source) if isinstance(source, Path) else source.getvalue(),
                 format=VIDEO_TYPES[name.suffix.lower()], width=560)
        if not isinstance(source, Path):
            st.caption("Original playback depends on browser support for the uploaded codec.")
    if not complete:
        return
    with columns[1]:
        st.subheader("Annotated video")
        if stats.get("browser_compatible"):
            st.video(str(job.output), format="video/mp4", width=560)
        else:
            st.info("The available encoder produced an MP4 for local playback. Open the download in a video player.")
        st.download_button("Download processed video", data=job.output.read_bytes,
                           file_name=f"{name.stem}_annotated.mp4", mime="video/mp4", on_click="ignore")
        if options["tracking"]:
            st.caption("Unique IDs accumulate within this clip. Missed detections or occlusion can split a track. "
                       "Each tracked ID can count toward the line total once.")
