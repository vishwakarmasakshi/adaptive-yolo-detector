from pathlib import Path
from threading import Event
from time import monotonic
import shutil

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ui import video


def video_app():
    from contextlib import nullcontext
    import streamlit as st
    from ui.video import leave_video_page, render_video_page

    if st.radio("Page", ["Video Detection", "Home"]) == "Video Detection":
        render_video_page(lambda model, cancelled=None: nullcontext(object()))
    else:
        leave_video_page()


def labeled(widgets, label):
    return next(w for w in widgets if w.label == label)


@pytest.fixture
def app(tmp_path, monkeypatch):
    example = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(str(example), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (32, 32))
    assert writer.isOpened()
    writer.write(np.full((32, 32, 3), 82, dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(video, "DEMO", example)
    at = AppTest.from_function(video_app, default_timeout=15).run()
    assert not at.exception
    yield at
    # Also clean up if an assertion failed while the job was still running.
    if "_video_session" in at.session_state:
        video._release_job(at.session_state["_video_session"])


def stats(*, cancelled=False):
    return dict(frames_processed=1, total_frames=1, elapsed_seconds=.1, processing_fps=10,
                counts=dict(visible=1, visible_by_class={"car": 1}, unique=1, unique_by_class={"car": 1},
                            crossings=0, crossings_by_class={}), cancelled=cancelled, browser_compatible=True)


def test_upload_and_settings_produce_download_then_invalidate(app, monkeypatch):
    from core import video_processor
    observed = {}

    def run(source, output, detector, **options):
        observed.update(options)
        assert Path(source).read_bytes() == video.DEMO.read_bytes()
        shutil.copyfile(source, output)
        return stats()

    monkeypatch.setattr(video_processor, "process_video", run)
    labeled(app.selectbox, "Video source").set_value("Upload a video").run()
    app.file_uploader[0].set_value(("road.mp4", video.DEMO.read_bytes(), "video/mp4")).run()
    labeled(app.checkbox, "Count crossings of a horizontal line").check().run()
    labeled(app.button, "Process video").click().run()
    job = app.session_state["_video_session"]["job"]
    assert job.done.wait(3)
    app.run()
    assert not app.error and not app.exception
    assert observed["tracking"] and observed["line_position"] == .5
    assert len(app.get("video")) == 2
    assert labeled(app.download_button, "Download processed video")
    assert set(app.table[0].value.columns) == {"Class", "Current frame", "Unique track IDs", "Tracks crossing line"}
    labeled(app.slider, "Video confidence threshold").set_value(.6).run()
    assert not app.download_button
    assert not job.output.parent.exists()


def test_cancel_running_job_and_cleanup_on_navigation(app, monkeypatch):
    from core import video_processor
    started = Event()

    def wait_for_cancel(source, output, detector, *, on_progress, cancelled, **options):
        on_progress(stats())
        started.set()
        deadline = monotonic() + 8
        while not cancelled() and monotonic() < deadline:
            Event().wait(.01)
        return stats(cancelled=cancelled())

    monkeypatch.setattr(video_processor, "process_video", wait_for_cancel)
    labeled(app.button, "Process video").click().run()
    assert started.wait(2)
    job = app.session_state["_video_session"]["job"]
    assert labeled(app.button, "Process video").disabled
    labeled(app.button, "Cancel processing").click().run()
    assert job.stop.is_set() and job.done.wait(3)
    app.run()
    assert not app.exception and not app.download_button
    assert any("cancelled" in item.value.lower() for item in app.info)
    labeled(app.radio, "Page").set_value("Home").run()
    assert not job.output.parent.exists()


def test_invalid_uploaded_container_fails_before_processing(app):
    labeled(app.selectbox, "Video source").set_value("Upload a video").run()
    app.file_uploader[0].set_value(("bad.mp4", b"not a container", "video/mp4")).run()
    assert app.error and not app.exception
    assert not app.download_button
    assert "job" not in app.session_state["_video_session"]
