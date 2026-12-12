from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from utils import file_handler
from utils.file_handler import decode_image, encode_png


def image_bytes(image, format="PNG", **options):
    stream = BytesIO()
    image.save(stream, format=format, **options)
    return stream.getvalue()


def test_png_download_round_trips_bgr():
    image = np.array([[[7, 41, 177], [210, 55, 23]]], dtype=np.uint8)
    data = encode_png(image)
    with Image.open(BytesIO(data)) as picture:
        assert picture.format == "PNG"
        assert picture.getpixel((0, 0)) == (177, 41, 7)
    np.testing.assert_array_equal(decode_image(data), image)


def test_jpeg_orientation_matches_displayed_pixels():
    pixels = np.tile(np.arange(24, dtype=np.uint8) * 10, (12, 1))
    exif = Image.Exif()
    exif[274] = 6  # Display with a clockwise quarter turn.
    data = image_bytes(Image.fromarray(pixels), "JPEG", exif=exif)
    with Image.open(BytesIO(data)) as picture:
        expected = np.rot90(np.asarray(picture.convert("RGB")), k=-1)
    decoded = decode_image(data)
    assert decoded.flags.c_contiguous
    np.testing.assert_array_equal(decoded, expected[:, :, ::-1])


def test_transparent_png_is_composited_on_white():
    pixels = np.array([[[255, 0, 0, 0], [255, 0, 0, 128]]], dtype=np.uint8)
    decoded = decode_image(image_bytes(Image.fromarray(pixels)))
    np.testing.assert_array_equal(decoded, [[[255, 255, 255], [127, 127, 255]]])


def test_palette_png_transparency():
    picture = Image.new("P", (2, 1))
    picture.putpalette([255, 0, 0, 0, 0, 255])
    picture.putdata([0, 1])
    decoded = decode_image(image_bytes(picture, transparency=0))
    np.testing.assert_array_equal(decoded, [[[255, 255, 255], [255, 0, 0]]])


def test_16_bit_gray_scales_to_8_bit():
    gray = np.array([[0, 32768, 65535]], dtype=np.uint16)
    decoded = decode_image(image_bytes(Image.fromarray(gray)))
    expected = np.array([[0, 128, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(decoded, np.repeat(expected[:, :, None], 3, axis=2))


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_truncated_image_is_rejected(format):
    data = image_bytes(Image.new("RGB", (16, 16)), format)
    with pytest.raises(ValueError, match="incomplete"):
        decode_image(data[:-1])


@pytest.mark.parametrize("data", [b"", b"unreadable", image_bytes(Image.new("L", (2, 2)), "GIF")])
def test_unsupported_uploads(data):
    with pytest.raises(ValueError, match="JPEG or PNG"):
        decode_image(data)


def test_decode_is_independent_of_third_party_image_open_hooks(monkeypatch):
    monkeypatch.setattr(Image, "open", lambda *a, **kw: pytest.fail("Third-party open hook called"))
    for format in ("JPEG", "PNG"):
        data = image_bytes(Image.new("RGB", (3, 3), "red"), format)
        assert decode_image(data).shape == (3, 3, 3)
    for data in (b"GIF89a", b"\xff\xd8\xffincomplete", b"\x89PNG\r\n\x1a\nincomplete"):
        with pytest.raises(ValueError, match="JPEG or PNG"):
            decode_image(data)


def test_large_dimensions_are_rejected_before_loading(monkeypatch):
    data = image_bytes(Image.new("RGB", (8, 8)))
    monkeypatch.setattr(file_handler, "MAX_IMAGE_PIXELS", 63)
    monkeypatch.setattr(Image.Image, "load", lambda *args: pytest.fail("Pixels were decoded"))
    with pytest.raises(ValueError, match="megapixels"):
        decode_image(data)


def test_byte_limit_checked_before_reading_image(monkeypatch):
    monkeypatch.setattr(file_handler, "MAX_UPLOAD_BYTES", 5)
    with pytest.raises(ValueError, match="MiB"):
        decode_image(b"123456")


def test_png_export_reports_invalid_input():
    with pytest.raises(ValueError, match="BGR"):
        encode_png(np.zeros((3, 3), dtype=np.uint8))
