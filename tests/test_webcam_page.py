from types import SimpleNamespace

import av
import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ui import webcam


def camera_app():
    from contextlib import nullcontext
    import streamlit as st
    from ui.webcam import leave_webcam_page, render_webcam_page

    if st.radio("Page", ["Live Webcam", "Home"]) == "Live Webcam":
        # Force a controlled detector error only if a test supplies a frame.
        render_webcam_page(lambda model, cancelled=None: nullcontext(object()))
    else:
        leave_webcam_page()


@pytest.fixture
def transport(monkeypatch):
    state = SimpleNamespace(playing=False, signalling=False)
    ctx = SimpleNamespace(state=state)
    calls = []

    def mocked(**options):
        st.session_state[options["key"]] = ctx
        calls.append(options)
        return ctx

    monkeypatch.setattr(webcam, "webrtc_streamer", mocked)
    at = AppTest.from_function(camera_app).run()
    assert not at.exception
    yield at, state, calls
    if "_webcam_session" in at.session_state:
        webcam._release(at.session_state["_webcam_session"])


def test_idle_page_uses_local_video_only_and_waits_for_browser_start(transport):
    app, _, calls = transport
    config = calls[-1]
    assert config["media_stream_constraints"]["audio"] is False
    assert config["frontend_rtc_configuration"] == config["server_rtc_configuration"] == {"iceServers": []}
    assert config["desired_playing_state"] is None
    assert config["sendback_audio"] is False
    assert config["translations"]["start"] == "Start Camera"
    assert config["translations"]["stop"] == "Stop Camera"
    assert app.session_state["_webcam_session"]["run"].snapshot()["frames"] == 0


def test_restart_and_navigation_create_fresh_run_and_ignore_late_ended(transport):
    app, state, calls = transport
    first = app.session_state["_webcam_session"]["run"]
    state.playing = True
    app.run()
    old_ended = calls[-1]["on_video_ended"]
    old_ended()
    state.playing = False
    app.run()
    second = app.session_state["_webcam_session"]["run"]
    assert first is not second
    old_ended()
    assert second.snapshot()["status"] == "waiting"
    app.radio[0].set_value("Home").run()
    assert second.snapshot()["status"] == "stopped"
    assert "_webcam_session" not in app.session_state
    assert not app.exception


def test_inference_error_requests_transport_stop_and_surfaces_error(transport):
    app, state, calls = transport
    state.playing = True
    calls[-1]["video_frame_callback"](av.VideoFrame.from_ndarray(np.zeros((16, 16, 3), np.uint8), format="bgr24"))
    app.run()
    assert not app.exception
    assert calls[-1]["desired_playing_state"] is False
    assert any("processing stopped" in error.value for error in app.error)
    state.playing = False
    app.run()
    assert calls[-1]["desired_playing_state"] is None
