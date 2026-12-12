# Adaptive YOLO Object Detection

## Phase 0 verification · 7 December 2026

The active project is in `~/Documents/adaptive-yolo-detector_folder`. After the initial audit of the project in Trash, its source files, weights, sample and existing virtual environment were copied into this workspace. The copied launchers and activation scripts now reference the workspace. Python 3.11.9, all three check scripts, shell activation and `pip check` were verified here. The SHA-256 hashes of both checkpoints and the sample match the audited originals.

| Check | Observed result |
| --- | --- |
| Project environment | Python 3.11.9, Apple Silicon, 8 GiB RAM. All 60 pins in `requirements.txt` matched the installed distributions. `pip check` passed. |
| Environment script | Imported PyTorch 2.15.0, OpenCV 5.1.0, Ultralytics 8.4.226, NumPy 2.4.6, Pandas 3.1.2, Streamlit 1.68.0 and psutil. CUDA unavailable. |
| Source files | All 10 project Python files compiled. `check_environment.py`, `check_models.py`, `check_quality.py`, and the image detection path through `main.py` ran successfully. |
| Weights | Both local checkpoints loaded sequentially as detection models. YOLOv8n is 5.96 MiB and YOLOv8s is 21.48 MiB. Both expose the same mapping: 0 person, 1 car, 2 truck, 3 motorcycle, 4 bus, 5 bike. |
| Sample quality | Brightness **116.43**, contrast **68.00**, Laplacian variance **3619.17**. The analyzer returned **Good**, an empty issues list, and `enhancement_required=False`. |
| CPU baseline | YOLOv8n, image size 640, confidence 0.25, IoU 0.45. The sample produced three person detections (0.858, 0.685, 0.646) and one truck detection (0.820). Saving and reopening the annotated JPEG succeeded at the source dimensions of 810 × 1080. |
| MPS and CPU selection | During Phase 0, a one-run override selected MPS on the Mac and returned three people and one truck. The sandbox selected CPU and reproduced the counts. Phase 3 added automatic device selection to the application. |
| Automated suite at Phase 0 | Pytest collected 0 tests (exit 5) during the initial audit. The checks above were executed directly. |

[Open the annotated CPU result](outputs/images/YOLOv8n_sample_detected.jpg)

## Phase 1 verification · 7 December 2026

`generate_test_images.py` now produces six synthetic JPEGs from `data/images/sample.jpg`. It scales intensity for the exposure and low-contrast cases, applies Gaussian blur, blends with a pale uniform layer for simulated haze, and adds seeded Gaussian noise. All six saved images retained the original 810 × 1080 dimensions and matched a second generation byte for byte. The source SHA-256 matched its Phase 0 value.

The existing analyzer measured the following values on the decoded JPEGs. The thresholds in `config/settings.py` are 60 and 200 for brightness, 35 for contrast and 100 for Laplacian variance.

| Image | Brightness | Contrast | Laplacian variance | Detected issues |
| --- | ---: | ---: | ---: | --- |
| sample.jpg | 116.43 | 68.00 | 3619.17 | None |
| dark.jpg | 25.59 | 14.94 | 166.31 | Low brightness, low contrast |
| bright.jpg | 227.26 | 13.62 | 151.08 | High brightness, low contrast |
| low_contrast.jpg | 125.11 | 17.02 | 224.15 | Low contrast |
| blurred.jpg | 116.44 | 58.56 | 3.19 | Blur suspected |
| hazy.jpg | 193.52 | 23.81 | 438.51 | Low contrast |
| noisy.jpg | 116.99 | 68.12 | 8524.48 | None |

Noise increased the Laplacian variance, and the noisy image passed all three quality checks. The haze simulation exercises contrast loss. Evaluating behavior in real adverse weather requires real examples.

**25 tests passed, 0 failed, 0 skipped.** They cover exact measurements, thresholds, multiple simultaneous issues, invalid inputs, saved JPEG behavior, repeatability and protection of existing files. A pytest import-path issue found during verification was fixed in `pytest.ini`.

Run these commands from the project root to inspect a generated image and run the suite.

```bash
printf '%s\n' blurred.jpg | ./.venv/bin/python check_quality.py
./.venv/bin/python -m pytest -q
```

Use `./.venv/bin/python generate_test_images.py` for first-time generation. Use `--overwrite` to refresh existing variants, or `--output-dir` to write a second set elsewhere.

## Phase 2 · Image enhancement

Original, Automatic and Manual modes return the image, the methods used, elapsed processing time, and before-and-after measurements. Automatic mode combines exposure correction, luminance CLAHE and mild sharpening according to the quality flags. Manual mode also offers basic dehazing and bilateral noise reduction. These two filters require an explicit choice because the quality analyzer measures brightness, contrast and sharpness.

| Input | Mode and methods | Observed result |
| --- | --- | --- |
| sample.jpg | Automatic, no filters | Output pixels matched the input exactly. |
| dark.jpg | Automatic, gamma and CLAHE | Brightness rose from 25.59 to 82.39 and contrast from 14.94 to 35.74. Both flags cleared. |
| bright.jpg | Automatic, brightness correction and CLAHE | Brightness fell from 227.26 to 172.98. Low contrast persisted. |
| blurred.jpg | Automatic, sharpening | Laplacian variance rose from 3.19 to 10.11. The blur flag persisted. |
| hazy.jpg | Manual, dehazing | Contrast rose from 23.81 to 34.12. |
| noisy.jpg | Manual, noise reduction | Laplacian variance fell from 8524.48 to 6252.42. |

The Phase 2 suite passed all 51 tests. The enhanced dark image was supplied to the local detector and its saved PNG was verified against the in-memory result. [View the enhanced example](outputs/images/dark_auto.png)

## Phase 3 · Local Streamlit app · 8 December 2026

Home, Image Detection and Image Enhancement are available from the sidebar. The app accepts JPEG and PNG uploads and includes the original sample and a dark test image. Detection displays four image panels, matched inference settings, per-class counts and confidence differences, prediction latency, and two downloadable full-resolution annotations. The enhancement page displays before-and-after measurements and exports a PNG.

The app holds one selected checkpoint and serializes paired predictions. It prefers MPS and retries on CPU after MPS-specific failures. If the second image triggers fallback, the original is run on CPU for the comparison. Identical inputs share one prediction. A CPU comparison on `dark.jpg` with YOLOv8n, confidence 0.25 and IoU 0.45 returned three people and one truck on each input. Both annotated PNGs round-tripped with identical pixels.

All 78 tests passed, with 0 failures and 0 skips. Coverage includes real CPU inference with both checkpoints, simulated MPS failure, uploaded and corrupt images, UI navigation, threshold changes, manual enhancement and downloads. The full-suite run exposed an interaction between Ultralytics and Pillow for unrecognized uploads. Decoding now uses the JPEG and PNG readers directly, and the regression test passes.

The local server returned HTTP health status `ok`. In a Chrome browser session on the Mac, the synthetic dark example rendered all four panels using YOLOv8n on MPS. It showed four detections on each version and both annotation download controls. [Browser screenshot](docs/images/detection-comparison.png)

Launch with `./.venv/bin/python -m streamlit run app.py`. The server binds to the Mac's loopback interface. Video processing, tracking and live webcam belong to subsequent phases. Detection accuracy metrics still require labeled evaluation data.

## Reproducing the baseline

Run these commands from the project directory containing `.venv`, `models/` and `data/`.

```bash
.venv/bin/python -m pip check
.venv/bin/python check_environment.py
.venv/bin/python check_models.py
printf '%s\n' sample.jpg | .venv/bin/python check_quality.py
printf '%s\n' 1 sample.jpg | .venv/bin/python main.py
```

The last command uses the configured detector device and writes `outputs/images/YOLOv8n_sample_detected.jpg`.

To inspect the actual prediction device, run the following from the same project directory.

```bash
.venv/bin/python - <<'PY'
from config.settings import DATA_DIR
from core.detector import ObjectDetector

model = ObjectDetector()
result = model.detect_image(DATA_DIR / "images" / "sample.jpg")
print("Predictor device", result["device"])
print("Detections", result["counts"])
PY
```
