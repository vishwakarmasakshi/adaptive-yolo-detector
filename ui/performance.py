"""Display locally generated evaluation reports without running inference."""

from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import MODEL_PATHS, OUTPUTS_DIR


def _report_directory(root, filename, label):
    reports = sorted(path.parent for path in root.glob(f"*/{filename}"))
    if not reports:
        return None
    if len(reports) == 1:
        st.caption(f"Report folder · {reports[0].name}")
        return reports[0]
    return st.selectbox(label, reports, format_func=lambda directory: directory.name)


def _results(directory, filename, columns):
    table = pd.read_csv(directory / filename)
    missing = set(columns) - set(table.columns)
    if missing or table.empty:
        raise ValueError(f"{filename} is empty or missing required columns.")
    st.dataframe(table[list(columns)].rename(columns=columns), hide_index=True, width="stretch")


def _downloads(directory, filenames):
    with st.container(horizontal=True):
        for name in filenames:
            path = directory / name
            if path.is_file():
                st.download_button(f"Download {name}", path.read_bytes, file_name=name,
                                   key=f"{directory.name}/{name}", on_click="ignore")


def _runtime(root):
    directory = _report_directory(root, "benchmark.csv", "Runtime report")
    if directory is None:
        st.info("Run the runtime benchmark to display latency, throughput and memory measurements.")
        return
    _results(directory, "benchmark.csv", {
        "experiment": "Experiment", "model": "Model", "input": "Input", "device": "Device",
        "prediction_ms": "Prediction (ms)", "enhancement_ms": "Enhancement (ms)",
        "end_to_end_ms": "End to end (ms)", "fps": "Images/s",
        "peak_sampled_rss_mib": "Peak sampled RSS (MiB)", "model_size_mib": "Weights (MiB)",
    })
    st.caption("Timings are averages across warmed runs. Images/s includes decoding, preprocessing and prediction. "
               "RSS measures resident memory for the Python process.")
    if (directory / "performance.png").is_file():
        st.image(str(directory / "performance.png"), width="stretch", alt="Runtime comparison for E1 through E4")
    _downloads(directory, ("benchmark.csv", "timings.csv", "metadata.json", "performance.png"))


def _accuracy(root):
    directory = _report_directory(root, "accuracy.csv", "Labeled evaluation report")
    if directory is None:
        st.info("Accuracy evaluation is pending. Supply a labeled YOLO validation or test split to measure precision, recall, F1 and mAP.")
        return
    _results(directory, "accuracy.csv", {
        "experiment": "Experiment", "model": "Model", "input": "Input", "split": "Split",
        "images": "Images", "targets": "Labeled objects", "precision": "Precision",
        "recall": "Recall", "f1": "F1", "map50": "mAP50", "map50_95": "mAP50–95",
    })
    for filename, title in (("accuracy.png", "Overall detection performance"), ("per_class.png", "Per-class performance")):
        if (directory / filename).is_file():
            st.image(str(directory / filename), width="stretch", alt=title)
    with st.expander("Per-class measurements"):
        _results(directory, "per_class.csv", {
            "experiment": "Experiment", "class_name": "Class", "targets": "Labeled objects",
            "predictions": "Predictions", "precision": "Precision", "recall": "Recall", "f1": "F1",
            "map50": "AP50", "map50_95": "AP50–95",
        })
    _downloads(directory, ("accuracy.csv", "per_class.csv", "metadata.json", "accuracy.png", "per_class.png"))


def render_performance(root=None):
    st.title("Model Performance")
    st.write("Compare the two checkpoints on original images and on the same images after adaptive enhancement.")
    columns = st.columns(len(MODEL_PATHS))
    for column, (name, path) in zip(columns, MODEL_PATHS.items()):
        size = f"{path.stat().st_size / 1024**2:.2f} MiB" if path.is_file() else "Weights missing"
        column.metric(name, size)
    root = Path(root) if root is not None else OUTPUTS_DIR / "reports"
    for title, show in (("Runtime", _runtime), ("Labeled accuracy", _accuracy)):
        st.subheader(title)
        try:
            show(root)
        except (ValueError, OSError, pd.errors.ParserError) as error:
            st.error(f"Could not read this report. {error}")


def render_about():
    st.title("About Project")
    st.write("This local computer vision app investigates how exposure, contrast and blur affect detections of people and vehicles. "
             "Its goal is to make preprocessing decisions visible and measure their effect on predictions and runtime.")
    st.subheader("System architecture")
    st.table([
        {"Stage": "Input", "Implementation": "Pillow and OpenCV decode uploaded images and video. WebRTC supplies browser camera frames."},
        {"Stage": "Quality and enhancement", "Implementation": "NumPy and OpenCV measure grayscale brightness, contrast and sharpness, then apply the selected filters."},
        {"Stage": "Detection", "Implementation": "Ultralytics and PyTorch run one six-class YOLOv8 model on Apple MPS or CPU."},
        {"Stage": "Tracking and counting", "Implementation": "ByteTrack associates successive boxes. Per-session counters track visible objects, unique IDs and optional video line crossings."},
        {"Stage": "Presentation and evaluation", "Implementation": "Streamlit displays results. Offline Python tools write CSV reports and Matplotlib figures."},
    ], hide_index=True)
    st.subheader("Limitations")
    st.write("Noise can increase measured sharpness. Strong blur can destroy detail, and a higher confidence score can still describe an incorrect box. "
             "Tracking IDs can change after occlusions. The two checkpoints recognize six classes.")
    st.subheader("Future improvements")
    st.write("Use labeled validation scenes to tune the quality thresholds and filter strengths. "
             "Reserve independently captured test scenes for the final comparison. Fine-tuning is an optional follow-up after baseline evaluation.")
