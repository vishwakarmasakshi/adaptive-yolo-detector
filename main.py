import cv2

from core.detector import ObjectDetector
from config.settings import DATA_DIR, OUTPUTS_DIR


def main():

    print("=" * 45)
    print("ADAPTIVE YOLO OBJECT DETECTION")
    print("=" * 45)

    print("1. YOLOv8n")
    print("2. YOLOv8s")

    choice = input("Select model: ").strip()

    if choice == "1":
        model_name = "YOLOv8n"

    elif choice == "2":
        model_name = "YOLOv8s"

    else:
        print("Invalid choice")
        return

    image_name = input(
        "Enter image filename: "
    ).strip()

    image_path = DATA_DIR / "images" / image_name

    if not image_path.is_file():
        print("Image not found:", image_path)
        return

    detector = ObjectDetector(model_name)

    result = detector.detect_image(image_path)

    print("\nDetection Results")
    print("-" * 45)

    print("Model:", model_name)

    print(
        "Total Objects:",
        result["total_objects"]
    )

    print(
        "Inference Time:",
        round(result["inference_time_ms"], 2),
        "ms"
    )

    print("\nClass-wise Counts:")

    for name, count in result["counts"].items():
        print(f"{name}: {count}")

    print("\nIndividual Detections:")

    for detection in result["detections"]:

        print(
            detection["class"],
            round(detection["confidence"], 3)
        )

    output_path = (
        OUTPUTS_DIR
        / "images"
        / f"{model_name}_{image_path.stem}_detected.jpg"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    saved = cv2.imwrite(
        str(output_path),
        result["annotated_image"]
    )

    if not saved:
        raise IOError("Failed to save output image")

    print("\nOutput saved:", output_path)


if __name__ == "__main__":
    main()