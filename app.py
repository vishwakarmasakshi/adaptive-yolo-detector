"""Local Streamlit interface for image, recorded-video and live camera detection."""

import gc
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Lock

import streamlit as st

from config.settings import CONFIDENCE_THRESHOLD, DATA_DIR, IMAGE_SIZE, IOU_THRESHOLD, MODEL_PATHS, OUTPUTS_DIR
from core.enhancement import enhance_image
from utils.file_handler import decode_image, encode_png


PAGES = ("Home", "Image Detection", "Image Enhancement", "Video Detection", "Live Webcam", "Model Performance", "About Project")
CLASSES = ("person", "car", "truck", "motorcycle", "bus", "bike")
EXAMPLES = {"Project sample": "sample.jpg", "Synthetic dark image": "dark.jpg"}
MODES = {"Automatic": "auto", "Original": "original", "Manual": "manual"}
FILTERS = {
    "denoise": "Noise reduction", "gamma": "Gamma correction",
    "brightness": "Brightness correction", "dehaze": "Basic dehazing",
    "clahe": "CLAHE", "sharpen": "Sharpening",
}


@st.cache_resource
def model_slot():
    # One model for the local app. Serialize model changes and paired predictions.
    return {"lock": Lock(), "detector": None}


@contextmanager
def selected_detector(slot, model_name, *, cancelled=None):
    from core.detector import ObjectDetector

    lock = slot["lock"]
    while not lock.acquire(timeout=0.2):
        if cancelled and cancelled():
            raise InterruptedError("Detection was stopped.")
    try:
        if cancelled and cancelled():
            raise InterruptedError("Detection was stopped.")
        if slot["detector"] is None or slot["detector"].model_name != model_name:
            if slot["detector"] is not None:
                slot["detector"] = None
                gc.collect()
            slot["detector"] = ObjectDetector(model_name)
        yield slot["detector"]
    finally:
        lock.release()


def run_comparison(model_name, original, enhanced, confidence, iou):
    from core.comparison import compare_detections

    with selected_detector(model_slot(), model_name) as detector:
        return compare_detections(detector, original, enhanced, confidence, iou)


def go_to(page):
    st.session_state.page = page


def home():
    intro, photo = st.columns([1.6, 1], gap="large", vertical_alignment="center")
    with intro:
        st.title("Adaptive and Real-Time Object Detection Using YOLOv8 and OpenCV")
        st.write("Explore how lighting, contrast and blur affect predictions from two locally trained object detectors.")
        st.button("Open image detection", type="primary", on_click=go_to, args=(PAGES[1],))
        st.button("Open image enhancement", on_click=go_to, args=(PAGES[2],))
        st.button("Open video detection", on_click=go_to, args=(PAGES[3],))
    example = OUTPUTS_DIR / "images" / "YOLOv8n_sample_detected.jpg"
    if example.is_file():
        photo.image(str(example), width=300, caption="Project sample · YOLOv8n detections")
    st.divider()
    workflow, models = st.columns(2, gap="large")
    with workflow:
        st.subheader("Image workflow")
        st.markdown("1. Measure brightness, contrast and sharpness.\n"
                    "2. Apply automatic or manually selected filters.\n"
                    "3. Compare predictions with identical detector settings.\n"
                    "4. Download the annotated images.")
    with models:
        st.subheader("Trained models")
        for name, path in MODEL_PATHS.items():
            size = f"{path.stat().st_size / 1024**2:.2f} MiB" if path.is_file() else "Weights missing"
            st.write(f"**{name}** · {size}")
        st.write("The models detect people, cars, trucks, motorcycles, buses and bikes.")
    st.subheader("Recorded video")
    st.write("Upload a clip to detect objects frame by frame. Enable ByteTrack to follow temporary IDs and count crossings of a horizontal line.")
    st.subheader("Live webcam")
    st.write("Preview detections and class counts from your browser camera. Open the camera page and select Start Camera when ready.")
    st.button("Open live webcam", on_click=go_to, args=("Live Webcam",))


def read_input():
    source = st.selectbox("Image source", [*EXAMPLES, "Upload an image"])
    if source == "Upload an image":
        upload = st.file_uploader("Upload a JPG, JPEG or PNG", type=["jpg", "jpeg", "png"], max_upload_size=20,
                                  help="Up to 20 MiB and 16 megapixels.")
        if upload is None:
            return None
        name, data = Path(upload.name).name, upload.getvalue()
    else:
        name = EXAMPLES[source]
        path = DATA_DIR / "images" / name
        if not path.is_file():
            raise ValueError(f"The example {name} is missing. Choose an uploaded image instead.")
        data = path.read_bytes()

    key = (name, sha256(data).digest())
    previous = st.session_state.get("decoded")
    if previous is None or previous[0] != key:
        st.session_state.pop("result", None)
        st.session_state.pop("decoded", None)
        image = decode_image(data)
        st.session_state.decoded = (key, image)
    return key, st.session_state.decoded[1]


def enhancement_controls():
    label = st.radio("Enhancement mode", list(MODES), horizontal=True)
    methods = ()
    if label == "Manual":
        methods = tuple(st.multiselect("Enhancement methods", list(FILTERS), format_func=FILTERS.get))
    return MODES[label], methods


def picture(column, title, image):
    column.markdown(f"**{title}**")
    column.image(image, channels="BGR", width=min(440, image.shape[1]), alt=title)


def show_quality(enhancement):
    before, after = enhancement["before"], enhancement["after"]
    rows = []
    for label, key in (("Brightness", "brightness"), ("Contrast", "contrast"),
                       ("Sharpness (Laplacian variance)", "sharpness")):
        rows.append({"Measurement": label, "Before": before[key], "After": after[key]})
    st.table(rows, hide_index=True)
    left, right = st.columns(2)
    left.write(f"**Before · {before['quality']}**")
    left.write(", ".join(before["issues"]) or "No issues flagged")
    right.write(f"**After · {after['quality']}**")
    right.write(", ".join(after["issues"]) or "No issues flagged")


def filter_summary(enhancement):
    names = ", ".join(FILTERS[name] for name in enhancement["applied_methods"]) or "None"
    st.caption(f"Applied filters: {names} · Quality analysis and filtering: "
               f"{enhancement['processing_time_ms']:.1f} ms")


def mean_confidence(detections):
    return sum(row["confidence"] for row in detections) / len(detections) if detections else None


def class_comparison(original, enhanced):
    rows = []
    for name in CLASSES:
        first = [row for row in original["detections"] if row["class"] == name]
        second = [row for row in enhanced["detections"] if row["class"] == name]
        left, right = mean_confidence(first), mean_confidence(second)
        delta = f"{100 * (right - left):+.1f} pp" if first and second else "—"
        rows.append({"Class": name, "Original count": len(first), "Enhanced count": len(second),
                     "Count change": len(second) - len(first),
                     "Original mean confidence": f"{left:.1%}" if first else "—",
                     "Enhanced mean confidence": f"{right:.1%}" if second else "—",
                     "Confidence change": delta})
    st.dataframe(rows, hide_index=True, width="stretch")


def show_result(page, name, image, enhancement, comparison):
    enhanced = enhancement["image"]
    stem = Path(name).stem
    st.subheader("Detection comparison" if comparison else "Enhancement result")
    filter_summary(enhancement)
    panels = st.columns(4 if comparison else 2)
    picture(panels[0], "Original image", image)
    picture(panels[1], "Enhanced image", enhanced)
    if page == "Image Enhancement":
        show_quality(enhancement)
        st.download_button("Download enhanced image", encode_png(enhanced), f"{stem}_enhanced.png",
                           mime="image/png", on_click="ignore")
        return

    first, second = comparison["original"], comparison["enhanced"]
    for column, label, result in ((panels[2], "original", first), (panels[3], "enhanced", second)):
        picture(column, f"Detection on {label} image", result["annotated_image"])
        time_label = f"{result['inference_time_ms']:.1f} ms"
        if label == "enhanced" and comparison["reused"]:
            time_label = "original prediction reused"
        column.write(f"**{result['total_objects']} objects** · {result['device'].upper()} · {time_label}")
        column.download_button(f"Download {label} detections", encode_png(result["annotated_image"]),
                               f"{stem}_{label}_detections.png", mime="image/png", on_click="ignore")
    if comparison["reused"]:
        st.caption("Both inputs have identical pixels. One prediction supplies both panels.")
    else:
        st.caption("Prediction time includes model warm-up on the first run. Use repeated, warmed runs for speed comparisons.")
    st.subheader("Class counts and confidence")
    class_comparison(first, second)
    st.caption("Mean confidence is computed across the detections in each class. "
               "Measuring accuracy requires labeled examples.")
    with st.expander("Individual detections"):
        detections = [
            {"Input": label, "Class": item["class"], "Confidence": f"{item['confidence']:.1%}",
             "Box (x1, y1, x2, y2)": ", ".join(str(round(v)) for v in item["bbox"])}
            for label, result in (("Original", first), ("Enhanced", second)) for item in result["detections"]
        ]
        if detections:
            st.dataframe(detections, hide_index=True)
        else:
            st.write("No objects met the confidence threshold.")
    with st.expander("Image quality measurements"):
        show_quality(enhancement)


def workspace(page):
    detection = page == "Image Detection"
    st.title(page)
    st.write("Compare detections on the same image before and after enhancement." if detection else
             "Compare image quality measurements and choose how to correct the image.")
    with st.container(border=True):
        selected = read_input()
        mode, methods = enhancement_controls()
        model, confidence, iou = None, CONFIDENCE_THRESHOLD, IOU_THRESHOLD
        if detection:
            a, b, c = st.columns(3)
            model = a.selectbox("Model", list(MODEL_PATHS))
            confidence = b.slider("Confidence threshold", 0.0, 1.0, CONFIDENCE_THRESHOLD, 0.01)
            iou = c.slider("IoU threshold", 0.0, 1.0, IOU_THRESHOLD, 0.01)
        run = st.button("Run detection" if detection else "Apply enhancement",
                        type="primary", disabled=selected is None)
    if selected is None:
        st.session_state.pop("result", None)
        st.session_state.pop("decoded", None)
        return
    file_key, image = selected
    signature = (page, file_key, mode, methods, model, confidence, iou)
    saved = st.session_state.get("result")
    if saved is not None and saved[0] != signature:
        st.session_state.pop("result")
        saved = None
    if run:
        with st.spinner("Processing image…"):
            enhancement = enhance_image(image, mode, methods)
            comparison = None
            if detection:
                comparison = run_comparison(model, image, enhancement["image"], confidence, iou)
            saved = (signature, enhancement, comparison)
            st.session_state.result = saved
    name = file_key[0]
    if saved is None:
        st.image(image, channels="BGR", width=min(350, image.shape[1]),
                 caption=f"{name} · {image.shape[1]} × {image.shape[0]} pixels")
    else:
        if detection:
            st.caption(f"{model} · Input size {IMAGE_SIZE} · Confidence {confidence:.2f} · IoU {iou:.2f}")
        show_result(page, name, image, saved[1], saved[2])


st.set_page_config(page_title="Adaptive YOLO", layout="wide")
st.sidebar.title("Adaptive YOLO")
page = st.sidebar.radio("Page", PAGES, key="page")
if page != "Video Detection" and "_video_session" in st.session_state:
    from ui.video import leave_video_page
    leave_video_page()
if page != "Live Webcam" and "_webcam_session" in st.session_state:
    from ui.webcam import leave_webcam_page
    leave_webcam_page()
if page == "Home":
    st.session_state.pop("result", None)
    st.session_state.pop("decoded", None)
    home()
elif page in ("Model Performance", "About Project"):
    from ui.performance import render_about, render_performance
    st.session_state.pop("result", None)
    st.session_state.pop("decoded", None)
    if page == "Model Performance":
        render_performance()
    else:
        render_about()
elif page in ("Video Detection", "Live Webcam"):
    st.session_state.pop("result", None)
    st.session_state.pop("decoded", None)
    model_context = partial(selected_detector, model_slot())
    if page == "Video Detection":
        from ui.video import render_video_page
        render_video_page(model_context)
    else:
        from ui.webcam import render_webcam_page
        render_webcam_page(model_context)
else:
    try:
        workspace(page)
    except MemoryError:
        st.session_state.pop("result", None)
        st.error("The image exceeded available memory. Try a smaller image.")
    except Exception as error:
        st.session_state.pop("result", None)
        st.error(f"Could not process this image. {error}")
