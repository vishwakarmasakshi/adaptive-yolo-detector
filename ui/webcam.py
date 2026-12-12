"""Live, video-only browser capture on the local Streamlit server."""

import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from config.settings import CONFIDENCE_THRESHOLD, IOU_THRESHOLD, MODEL_PATHS
from core.webcam import WebcamSession


TRANSPORT_KEY = "live_camera_transport"
TRANSLATIONS = {
    "start": "Start Camera",
    "stop": "Stop Camera",
    "select_device": "Preview and select camera",
    "device_access_denied": "Camera access was denied. Allow camera access in the browser and try again.",
    "device_not_available": "No camera is available. Connect a camera or choose another device.",
}


def _release(state):
    run = state.pop("run", None)
    if run is not None:
        run.close()
    state.clear()


@st.cache_resource(scope="session", on_release=_release, show_spinner=False)
def _page_state():
    return {}


def leave_webcam_page():
    state = st.session_state.pop("_webcam_session", None)
    if state is not None:
        _release(state)


@st.fragment(run_every=0.5)
def _live_stats(run, tracking):
    snapshot = run.snapshot()
    if snapshot["status"] in {"stopped", "error"}:
        # A full rerun also tells the browser to release its tracks.
        st.rerun()
    if snapshot["status"] == "waiting":
        st.info("Camera connecting · waiting for the first processed frame.")
        return
    st.success(f"Camera live · {snapshot['device'].upper()}")
    counts = snapshot["counts"]
    visible, rate = st.columns(2)
    visible.metric("Currently visible", counts["visible"])
    rate.metric("Processing FPS", f"{snapshot['fps']:.1f}")
    names = sorted(counts["visible_by_class"].keys() | counts["unique_by_class"].keys())
    if names:
        rows = []
        for name in names:
            row = {"Class": name, "Currently visible": counts["visible_by_class"].get(name, 0)}
            if tracking:
                row["Unique track IDs"] = counts["unique_by_class"].get(name, 0)
            rows.append(row)
        st.table(rows, hide_index=True)
    else:
        st.caption("No trained classes detected in this frame.")


def render_webcam_page(model_context):
    st.title("Live Webcam")
    st.write("Use your browser camera to detect people, cars, trucks, motorcycles, buses and bikes.")
    state = _page_state()
    st.session_state["_webcam_session"] = state
    previous = st.session_state.get(TRANSPORT_KEY)
    busy = bool(previous and (previous.state.playing or previous.state.signalling))
    a, b, c = st.columns(3)
    model = a.selectbox("Camera model", list(MODEL_PATHS), disabled=busy)
    conf = b.slider("Camera confidence threshold", 0.0, 1.0, CONFIDENCE_THRESHOLD, 0.01, disabled=busy)
    iou = c.slider("Camera IoU threshold", 0.0, 1.0, IOU_THRESHOLD, 0.01, disabled=busy)
    a, b = st.columns(2)
    enhancement = a.toggle("Adaptive enhancement", value=True, disabled=busy)
    tracking = b.toggle("Object tracking", value=True, disabled=busy)
    options = (model, enhancement, tracking, conf, iou)
    run = state.get("run")
    stats = run.snapshot() if run else {}
    ended = stats.get("status") in {"stopped", "error"}
    if stats.get("error"):
        state["message"] = stats["error"]
    if run is None or (not busy and (ended or state.get("busy") or options != state.get("options"))):
        if run:
            run.close()
        run = WebcamSession(model_context, model, enhancement=enhancement, tracking=tracking,
                            confidence=conf, iou=iou)
        state.update(run=run, options=options)
        ended = False
    state["busy"] = busy
    st.caption("Video is processed on this Mac. Microphone capture and recording are off.")
    ctx = webrtc_streamer(
        key=TRANSPORT_KEY, mode=WebRtcMode.SENDRECV,
        frontend_rtc_configuration={"iceServers": []}, server_rtc_configuration={"iceServers": []},
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                            "frameRate": {"ideal": 15, "max": 20}}, "audio": False},
        sendback_audio=False, video_html_attrs={"autoPlay": True, "playsInline": True, "muted": True,
                                               "style": {"width": "100%", "maxHeight": "460px"}},
        translations=TRANSLATIONS, desired_playing_state=False if ended and busy else None,
        video_frame_callback=run.recv, on_video_ended=run.close, async_processing=True,
    )
    if state.get("message"):
        st.error(f"Camera processing stopped. {state['message']}")
    if ctx.state.playing and not ended:
        state.pop("message", None)
        _live_stats(run, tracking)
    elif ctx.state.signalling:
        st.info("Camera connecting. Allow camera access if your browser prompts you.")
    elif ended and busy:
        st.info("Camera stopping.")
    else:
        st.info("Camera stopped. Select Start Camera when ready.")
        st.caption("If the camera is unavailable, check your browser’s camera permission and selected device.")
