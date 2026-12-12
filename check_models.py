import gc
from pathlib import Path
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent / "models"

model_paths = {
    "YOLOv8n": MODELS_DIR / "best8n.pt",
    "YOLOv8s": MODELS_DIR / "best8s.pt"
}

class_names = {}

for model_name, model_path in model_paths.items():

    print("\n" + "=" * 45)
    print("Model:", model_name)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = YOLO(str(model_path))

    print("Model loaded successfully!")
    print("Task:", model.task)
    print("Number of classes:", len(model.names))

    print("\nClass Names:")

    for class_id, name in model.names.items():
        print(class_id, ":", name)

    size = model_path.stat().st_size / (1024 ** 2)

    print("\nModel size:", round(size, 2), "MB")

    class_names[model_name] = model.names.copy()

    del model
    gc.collect()

assert class_names["YOLOv8n"] == class_names["YOLOv8s"], \
    "Model classes do not match"

print("\nBoth models verified successfully!")