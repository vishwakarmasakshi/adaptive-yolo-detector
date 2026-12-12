from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

MODEL_PATHS = {
    "YOLOv8n": MODELS_DIR / "best8n.pt",
    "YOLOv8s": MODELS_DIR / "best8s.pt"
}

DEFAULT_MODEL = "YOLOv8n"

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMAGE_SIZE = 640

DEVICE = "auto"  # Prefer Apple MPS when available. Set to "cpu" to force CPU.

# Image quality thresholds

LOW_BRIGHTNESS_THRESHOLD = 60
HIGH_BRIGHTNESS_THRESHOLD = 200
LOW_CONTRAST_THRESHOLD = 35
BLUR_THRESHOLD = 100
