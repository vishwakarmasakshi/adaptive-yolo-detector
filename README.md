# Adaptive and Real-Time Object Detection Using YOLOv8 and OpenCV

## Project Overview

An end-to-end computer vision application that integrates adaptive image enhancement with YOLOv8-based object detection, multi-object tracking and real-time video processing.

The system automatically analyses image quality using brightness, contrast and sharpness measurements and selectively applies suitable image enhancement techniques before object detection.

The application supports images, recorded videos and live webcam feeds through an interactive Streamlit interface.

The main objective is to investigate object detection performance under challenging image conditions without requiring mandatory model retraining.

## Problem Statement

Traditional object detection systems may experience reduced detection performance under challenging image conditions, including:

- Low-light environments
- Excessive brightness
- Low contrast
- Hazy environments
- Blurry images
- Image noise

This project introduces an adaptive preprocessing pipeline that identifies image quality problems and applies appropriate enhancement techniques before passing the image to a trained object detector.

## Key Features

- Automatic image quality assessment
- Adaptive image enhancement
- Manual enhancement selection
- YOLOv8n and YOLOv8s object detection
- Original versus enhanced image comparison
- Recorded video object detection
- ByteTrack-based multi-object tracking
- Class-wise object counting
- Unique tracking ID counting
- Virtual-line crossing detection
- Live webcam detection
- Confidence and IoU threshold adjustment
- CPU and Apple MPS support
- Downloadable annotated images and videos
- Model evaluation and runtime benchmarking
- Interactive Streamlit dashboard
- Automated testing using Pytest

## System Architecture

```mermaid
flowchart TD
    A[Image / Video / Webcam] --> B[Input Validation]
    B --> C[Image Quality Analysis]
    C --> D{Enhancement Required?}
    D -->|Yes| E[Adaptive Image Enhancement]
    D -->|No| F[Preserve Original Image]
    E --> G[YOLOv8 Object Detection]
    F --> G
    G --> H{Input Type}
    H -->|Image| I[Original vs Enhanced Comparison]
    H -->|Video or Webcam| J[ByteTrack Tracking and Counting]
    I --> K[Streamlit Dashboard]
    J --> K
    K --> L[Results and Downloads]
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| YOLOv8 | Deep learning-based object detection |
| Ultralytics | Model inference and training |
| PyTorch | Neural network execution |
| OpenCV | Image enhancement and video processing |
| NumPy | Numerical and pixel-level calculations |
| Pillow | Image loading and validation |
| ByteTrack | Multi-object tracking |
| Pandas | Result analysis |
| Matplotlib | Performance visualisation |
| Streamlit | Interactive web application |
| Streamlit-WebRTC | Live webcam streaming |
| PyAV | Video frame processing |
| Psutil | Resource monitoring |
| Pytest | Automated testing |

## Trained Models

The application reuses two previously trained custom YOLOv8 object detection models.

| Model | Model File | Size |
|---|---|---:|
| YOLOv8n (Nano) | `models/best8n.pt` | 5.96 MiB |
| YOLOv8s (Small) | `models/best8s.pt` | 21.48 MiB |

YOLOv8n provides a lightweight detection option, while YOLOv8s offers greater model capacity.

The application supports CPU inference and Apple Metal Performance Shaders (MPS), with CPU fallback for supported MPS-related errors.

### Supported Object Classes

| Class ID | Object |
|---:|---|
| 0 | Person |
| 1 | Car |
| 2 | Truck |
| 3 | Motorcycle |
| 4 | Bus |
| 5 | Bike |

### Default Model Configuration

| Parameter | Value |
|---|---|
| Default model | YOLOv8n |
| Confidence threshold | 0.25 |
| IoU threshold | 0.45 |
| Inference image size | 640 |
| Device | Automatic selection |

## Image Quality Analysis

The system analyses input images using three quality measurements.

| Measurement | Method | Threshold |
|---|---|---|
| Low brightness | Mean grayscale intensity | Below 60 |
| High brightness | Mean grayscale intensity | Above 200 |
| Low contrast | Standard deviation | Below 35 |
| Potential blur | Laplacian variance | Below 100 |

The thresholds are configurable in `config/settings.py`.

These measurements are rule-based quality indicators rather than trained weather classification models.

## Adaptive Image Enhancement

The application selects suitable image enhancement techniques according to the detected quality problems.

| Image Condition | Enhancement Technique |
|---|---|
| Low brightness | Gamma correction |
| Excessive brightness | Brightness correction |
| Low contrast | CLAHE |
| Potential blur | Unsharp masking |
| Multiple quality issues | Combination of applicable filters |
| Normal image | No enhancement |

Additional manual enhancement techniques include:

- Basic image dehazing
- Bilateral filtering for noise reduction

### Enhancement Modes

| Mode | Description |
|---|---|
| Original | Performs detection without modifying the image |
| Automatic | Selects enhancement techniques based on image quality |
| Manual | Allows users to select enhancement techniques |

If the original image has acceptable quality, the automatic mode preserves the original pixels. Consequently, original and enhanced predictions may be identical.

## Image Object Detection

The Image Detection module allows users to:

- Upload JPEG or PNG images.
- Select YOLOv8n or YOLOv8s.
- Configure confidence and IoU thresholds.
- Select an enhancement mode.
- Compare original and enhanced images.
- Visualise bounding boxes and confidence scores.
- View class-wise object counts.
- Inspect individual predictions.
- Download annotated images.

Both predictions use identical model configurations for a fair comparison.

When the original and enhanced images contain identical pixels, the application reuses the original prediction to avoid unnecessary inference.

## Video Object Detection

The video processing module supports recorded video inputs and performs sequential frame processing.

For each frame, the system:

1. Reads the input frame.
2. Analyses image quality.
3. Applies enhancement when required.
4. Performs YOLOv8 object detection.
5. Tracks and counts objects when enabled.
6. Generates an annotated output frame.

Frames are processed sequentially to reduce memory consumption.

The application displays processing progress, object counts, processing speed and downloadable video results.

## Multi-Object Tracking

ByteTrack is integrated with YOLOv8 to associate detected objects across consecutive video frames.

The tracking module assigns temporary tracking IDs to detected objects and attempts to maintain their identities while they move through the scene.

Tracking helps reduce repeated counting of the same object across consecutive frames.

## Object Counting

The system supports three counting methods:

| Counting Method | Description |
|---|---|
| Current-frame counting | Counts objects currently visible |
| Unique-track counting | Counts distinct tracking IDs observed |
| Line-crossing counting | Counts tracked objects crossing a virtual horizontal line |

Tracking IDs may change during occlusion or missed detections. Therefore, unique tracking ID counts are not guaranteed to represent exact physical object counts.

## Live Webcam Detection

The application includes browser-based live webcam detection using Streamlit-WebRTC.

Features include:

- Start and Stop Camera controls
- Live object detection
- Adaptive image enhancement
- Optional object tracking
- Class-wise object counts
- Bounding box visualisation
- Processing FPS

Camera access requires user interaction and browser permission.

Physical webcam functionality should be verified on the target device.

## Streamlit Application

The application contains seven main pages.

| Page | Functionality |
|---|---|
| Home | Project overview and workflow |
| Image Detection | Image detection and prediction comparison |
| Image Enhancement | Automatic and manual image enhancement |
| Video Detection | Video processing, tracking and counting |
| Live Webcam | Browser-based live object detection |
| Model Performance | Evaluation and benchmarking reports |
| About Project | Project methodology and limitations |

## Application Screenshots

### Home Page

![Home Page](docs/images/home.png)

### Original vs Enhanced Detection Comparison

![Detection Comparison](docs/images/detection-comparison.png)

## Experimental Results

The image enhancement pipeline was tested using synthetically degraded versions of a sample image.

### Image Enhancement Results

| Image Condition | Measurement | Before Enhancement | After Enhancement |
|---|---|---:|---:|
| Dark image | Brightness | 25.59 | 82.39 |
| Dark image | Contrast | 14.94 | 35.74 |

Automatic gamma correction and CLAHE improved the brightness and contrast measurements of the synthetic dark image.

### Object Detection Comparison

The following results were obtained using YOLOv8n on the synthetic dark image, with confidence threshold 0.25 and IoU threshold 0.45.

| Object Class | Original Image | Enhanced Image |
|---|---:|---:|
| Person | 3 | 3 |
| Truck | 1 | 1 |
| Total Detections | 4 | 4 |

The enhancement pipeline improved image quality while preserving the number of detected objects in this example.

These results demonstrate the functionality of the preprocessing pipeline. They do not establish an improvement in object detection accuracy.

## Model Evaluation

The project includes an evaluation pipeline for comparing the following experimental configurations.

| Experiment | Model | Input Type |
|---|---|---|
| E1 | YOLOv8n | Original images |
| E2 | YOLOv8s | Original images |
| E3 | YOLOv8n | Adaptively enhanced images |
| E4 | YOLOv8s | Adaptively enhanced images |

The evaluation pipeline supports:

- Precision
- Recall
- F1 Score
- mAP50
- mAP50–95
- Class-wise detection performance

Formal accuracy evaluation requires an independent labelled dataset and is currently pending.

## Runtime Benchmarking

The project includes benchmarking utilities for comparing computational performance.

The benchmarking pipeline measures:

- Model size
- Prediction latency
- Image enhancement processing time
- End-to-end processing time
- Processing FPS
- Memory consumption

Actual runtime results depend on the selected model, input resolution, processing configuration and hardware.

## Project Structure

```text
adaptive-yolo-detector/
│
├── config/
│   └── settings.py
│
├── core/
│   ├── quality_analysis.py
│   ├── enhancement.py
│   ├── enhancement_filters.py
│   ├── detector.py
│   ├── comparison.py
│   ├── video_processor.py
│   ├── tracker.py
│   ├── counter.py
│   └── webcam.py
│
├── models/
│   ├── best8n.pt
│   └── best8s.pt
│
├── data/
│   ├── images/
│   └── videos/
│
├── evaluation/
│   ├── accuracy.py
│   ├── benchmark.py
│   ├── dataset.py
│   └── fine_tune.py
│
├── ui/
│   ├── video.py
│   ├── webcam.py
│   └── performance.py
│
├── utils/
│   └── file_handler.py
│
├── tests/
├── docs/
├── outputs/
│
├── app.py
├── main.py
├── check_environment.py
├── check_models.py
├── check_quality.py
├── generate_test_images.py
├── enhance_image.py
├── requirements.txt
├── PROGRESS.md
├── INTERVIEW_GUIDE.md
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- pip
- Compatible CPU or GPU
- Webcam for optional live detection

### Step 1: Clone the Repository

After publishing the repository, run:

```bash
git clone https://github.com/vishwakarmasakshi/adaptive-yolo-detector.git
cd adaptive-yolo-detector
```

### Step 2: Create a Virtual Environment

```bash
python3.11 -m venv .venv
```

### Step 3: Activate the Environment

macOS or Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project was developed using macOS and Apple Silicon. Some dependencies may require platform-specific adjustments on other operating systems.

### Step 5: Verify the Environment

```bash
python -m pip check
python check_environment.py
python check_models.py
```

Ensure that both trained model files are available inside the `models/` directory.

## Running the Application

```bash
python -m streamlit run app.py
```

Open the application in a browser:

http://localhost:8501

Press `Ctrl+C` in the terminal to stop the application.

## How to Use

### Image Detection

1. Open the Streamlit application.
2. Select Image Detection.
3. Upload a JPEG or PNG image or select a project sample.
4. Select YOLOv8n or YOLOv8s.
5. Configure confidence and IoU thresholds.
6. Select Original, Automatic or Manual enhancement.
7. Run detection.
8. Compare predictions and download the annotated results.

### Video Detection

1. Select Video Detection.
2. Upload a recorded road video.
3. Select the detection model.
4. Configure image enhancement.
5. Enable tracking and counting if required.
6. Process the video.
7. Preview and download the annotated video.

### Live Webcam

1. Select Live Webcam.
2. Configure the model and enhancement settings.
3. Click Start Camera.
4. Grant browser camera permission.
5. View live detection results.
6. Click Stop Camera when finished.

## Synthetic Test Images

The project includes a utility for generating degraded test images.

```bash
python generate_test_images.py
```

Generated examples include:

| File | Condition |
|---|---|
| `sample.jpg` | Original sample image |
| `dark.jpg` | Low brightness |
| `bright.jpg` | Excessive brightness |
| `low_contrast.jpg` | Low contrast |
| `blurred.jpg` | Gaussian blur |
| `hazy.jpg` | Synthetic haze |
| `noisy.jpg` | Synthetic noise |

These images are intended for controlled functional testing rather than formal evaluation on real adverse-weather datasets.

## Command-Line Tools

### Verify Trained Models

```bash
python check_models.py
```

### Check Image Quality

```bash
python check_quality.py
```

### Run Basic Object Detection

```bash
python main.py
```

### Apply Manual Image Enhancement

```bash
python enhance_image.py data/images/noisy.jpg --mode manual --methods denoise
```

## Automated Testing

The project uses Pytest for automated software testing.

```bash
python -m pytest -q
```

The test suite covers image quality analysis, image enhancement, input validation, object detection, tracking, counting, video processing and camera-related functionality.

Refer to `PROGRESS.md` for recorded verification results.
 
 ### Test Results

- Total tests: 124
- Passed: 124
- Failed: 0
- Execution time: 8.32 seconds
- Test framework: Pytest

## Project Applications

Potential applications include:

- Intelligent traffic monitoring
- Road vehicle detection
- Traffic density estimation
- Pedestrian detection
- Vehicle tracking and counting
- Low-visibility image analysis
- Computer vision research
- Real-time object detection demonstrations

## Limitations

- Object detection is limited to the six trained classes.
- Image quality thresholds are heuristic and may require calibration for different datasets.
- The automatic quality analyser does not explicitly classify weather conditions.
- Noise can artificially increase Laplacian variance.
- Sharpening cannot recover all information lost through severe blur.
- Enhancement may not improve every detection result.
- Tracking IDs may change when objects become occluded.
- Real-time processing performance depends on available hardware.
- Formal accuracy evaluation on an independent labelled dataset is pending.
- Evaluation on real adverse-weather imagery is pending.

## Future Improvements

- Evaluate performance on real nighttime, rainy and foggy datasets.
- Complete original versus enhanced accuracy experiments.
- Improve automatic noise and haze detection.
- Optimise enhancement thresholds using validation data.
- Investigate lightweight model fine-tuning.
- Improve detection and tracking under severe occlusion.
- Optimise real-time video processing performance.

## Acknowledgements

This project uses the following open-source technologies:

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [ByteTrack](https://github.com/ifzhang/ByteTrack)
- [Streamlit](https://streamlit.io/)
- [Streamlit-WebRTC](https://github.com/whitphx/streamlit-webrtc)

The sample image is sourced from Ultralytics project assets.

Use and redistribution of the source code, trained models and sample assets are subject to their applicable licensing requirements.

## Author

**Sakshi Vishwakarma**

M.Sc. Computer Science  
National Institute of Technology, Tiruchirappalli

GitHub: [vishwakarmasakshi](https://github.com/vishwakarmasakshi)

---

Adaptive image preprocessing, deep learning-based object detection and real-time multi-object tracking in a unified computer vision application.