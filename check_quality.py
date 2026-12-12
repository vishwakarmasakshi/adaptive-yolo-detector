import cv2

from core.quality_analysis import ImageQualityAnalyzer
from config.settings import DATA_DIR


image_name = input("Enter image filename: ").strip()

image_path = DATA_DIR / "images" / image_name

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to read image")

analyzer = ImageQualityAnalyzer()

result = analyzer.analyze(image)

print("\n" + "=" * 45)
print("IMAGE QUALITY ANALYSIS")
print("=" * 45)

print("Image:", image_name)
print("Brightness:", result["brightness"])
print("Contrast:", result["contrast"])
print("Sharpness:", result["sharpness"])
print("Image Quality:", result["quality"])

print("\nDetected Issues:")

if result["issues"]:

    for issue in result["issues"]:
        print("-", issue)

else:
    print("No issues detected")

print(
    "\nEnhancement Required:",
    result["enhancement_required"]
)