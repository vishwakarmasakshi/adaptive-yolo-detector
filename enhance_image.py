"""Enhance a local image and compare its quality measurements."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from config.settings import DATA_DIR, OUTPUTS_DIR
from core.enhancement import METHODS, MODES, enhance_image


def save_png(image, output, overwrite):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "image.png"
        if not cv2.imwrite(str(staged), image):
            raise OSError(f"Could not encode the output image at {output}")
        if overwrite:
            staged.replace(output)
        else:
            # Publish the completed image only if the filename is still available.
            os.link(staged, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=DATA_DIR / "images" / "sample.jpg")
    parser.add_argument("--mode", choices=MODES, default="auto")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHODS), default=(),
                        help="Enhancements to apply in manual mode.")
    parser.add_argument("--output", type=Path, help="Destination PNG (default: outputs/images/<stem>_<mode>.png).")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output PNG.")
    args = parser.parse_args(argv)
    source = args.input
    output = args.output or OUTPUTS_DIR / "images" / f"{source.stem}_{args.mode}.png"

    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input file does not exist: {source}")
        if source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Choose a JPG, JPEG or PNG input file.")
        if output.suffix.lower() != ".png":
            raise ValueError("Choose a .png output path.")
        if output.exists() and output.samefile(source):
            raise ValueError("Choose a different output path to preserve the source image.")
        if not args.overwrite and (output.exists() or output.is_symlink()):
            raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")
        image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Could not decode the input image: {source}")
        grayscale = image.ndim == 2
        if grayscale:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        result = enhance_image(image, mode=args.mode, methods=args.methods)
        enhanced = result["image"]
        if grayscale:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        save_png(enhanced, output, args.overwrite)
    except MemoryError:
        parser.exit(1, "Insufficient memory to process this image. Try a smaller image.\n")
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Enhancement failed: {error}\n")

    before, after = result["before"], result["after"]
    print(f"{'Measurement':<16}{'Before':>12}{'After':>12}")
    for key in ("brightness", "contrast", "sharpness"):
        print(f"{key.title():<16}{before[key]:>12.2f}{after[key]:>12.2f}")
    print(f"{'Quality':<16}{before['quality']:>12}{after['quality']:>12}")
    print("Issues before:", ", ".join(before["issues"]) or "none")
    print("Issues after:", ", ".join(after["issues"]) or "none")
    print("Methods:", ", ".join(result["applied_methods"]) or "none")
    print(f"Processing time: {result['processing_time_ms']:.2f} ms")
    print("Output:", output)


if __name__ == "__main__":
    main()
