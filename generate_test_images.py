"""Create six synthetic image-quality fixtures from a local photograph."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from config.settings import DATA_DIR


IMAGE_DIR = DATA_DIR / "images"
VARIANTS = ("dark", "bright", "low_contrast", "blurred", "hazy", "noisy")


def _variants(image):
    """Yield one modified BGR image at a time."""
    yield "dark", cv2.convertScaleAbs(image, alpha=0.22)
    yield "bright", cv2.convertScaleAbs(image, alpha=0.2, beta=204)
    yield "low_contrast", cv2.convertScaleAbs(image, alpha=0.25, beta=96)
    yield "blurred", cv2.GaussianBlur(image, (0, 0), sigmaX=4)
    # Blend with a uniform pale veil to simulate a washed-out scene.
    yield "hazy", cv2.convertScaleAbs(image, alpha=0.35, beta=0.65 * 235)

    rng = np.random.default_rng(42)
    noisy = rng.standard_normal(image.shape, dtype=np.float32)
    noisy *= 25
    noisy += image
    np.clip(noisy, 0, 255, out=noisy)
    yield "noisy", np.rint(noisy).astype(np.uint8)


def generate_test_images(
    source: Path = IMAGE_DIR / "sample.jpg",
    output_dir: Path = IMAGE_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write six JPEGs and return their paths keyed by variant name."""
    source, output_dir = Path(source), Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Source image does not exist: {source}")
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode source image: {source}")

    paths = {name: output_dir / f"{name}.jpg" for name in VARIANTS}
    for path in paths.values():
        if path.exists() and path.samefile(source):
            raise ValueError(f"Output would replace the source image: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected a JPEG file path: {path}")
        if not overwrite and (path.exists() or path.is_symlink()):
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to regenerate.")

    output_dir.mkdir(parents=True, exist_ok=True)
    # Finish encoding all six before publishing the files into the output directory.
    with TemporaryDirectory(dir=output_dir) as staging:
        for name, variant in _variants(image):
            staged = Path(staging) / paths[name].name
            if not cv2.imwrite(str(staged), variant, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f"Could not write {name} fixture in {output_dir}")
        for path in paths.values():
            staged = Path(staging) / path.name
            if overwrite:
                staged.replace(path)
            else:
                # An existing name stays protected even if another run creates it now.
                os.link(staged, path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=IMAGE_DIR / "sample.jpg")
    parser.add_argument("--output-dir", type=Path, default=IMAGE_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing variant files.")
    args = parser.parse_args()
    try:
        paths = generate_test_images(args.source, args.output_dir, overwrite=args.overwrite)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Image generation failed: {error}\n")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
