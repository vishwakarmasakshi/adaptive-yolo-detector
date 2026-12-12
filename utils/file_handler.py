"""Image upload and download helpers for the local Streamlit app."""

from io import BytesIO
from struct import error as StructError

import cv2
import numpy as np
from PIL import Image, ImageOps, JpegImagePlugin, PngImagePlugin


MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
_PNG_END = b"\x00\x00\x00\x00IEND\xaeB\x60\x82"


def decode_image(data: bytes) -> np.ndarray:
    """Read JPEG/PNG bytes into oriented 8-bit BGR, compositing alpha on white.

    The 20 MiB input limit and 16 megapixel dimension limit are checked before
    allocating a full frame. For animated PNGs, use the first displayed image.
    """
    if not isinstance(data, bytes) or not data:
        raise ValueError("The image is empty. Choose a JPEG or PNG file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("The image exceeds the 20 MiB upload limit.")
    # Use the two supported readers directly: Ultralytics changes PIL.Image.open
    # to try installing additional decoders when an input cannot be identified.
    if data.startswith(b"\xff\xd8\xff"):
        reader = JpegImagePlugin.JpegImageFile
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        reader = PngImagePlugin.PngImageFile
    else:
        raise ValueError("Choose a valid JPEG or PNG image.")
    try:
        with reader(BytesIO(data)) as header:
            if header.width * header.height > MAX_IMAGE_PIXELS:
                raise Image.DecompressionBombError()
            if header.format == "PNG" and not data.endswith(_PNG_END):
                raise OSError("Incomplete PNG end chunk")
            header.verify()

        # Pillow requires a fresh image after verify(). Loading here also checks
        # compressed JPEG data that cannot be validated from its header alone.
        with reader(BytesIO(data)) as image:
            ImageOps.exif_transpose(image, in_place=True)
            if image.mode.startswith("I;16"):
                samples = np.asarray(image)
                gray = (samples >> 8).astype(np.uint8)
                if "transparency" in image.info:
                    gray[samples == image.info["transparency"]] = 255
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = image.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except Image.DecompressionBombError as error:
        raise ValueError("Resize the image to 16 megapixels or fewer.") from error
    except (OSError, ValueError, SyntaxError, StructError) as error:
        raise ValueError("Choose a valid JPEG or PNG. The file may be damaged or incomplete.") from error


def encode_png(image: np.ndarray) -> bytes:
    """Encode an 8-bit BGR frame as lossless PNG download bytes."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
        raise ValueError("Expected a non-empty 8-bit BGR image for PNG export.")
    try:
        success, buffer = cv2.imencode(".png", image)
    except cv2.error as error:
        raise ValueError("Could not create the PNG download.") from error
    if not success:
        raise ValueError("Could not create the PNG download.")
    return buffer.tobytes()
