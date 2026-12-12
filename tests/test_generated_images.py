import cv2
import numpy as np
import pytest

from core.quality_analysis import ImageQualityAnalyzer
from generate_test_images import generate_test_images


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    directory = tmp_path_factory.mktemp("quality-fixtures")
    source = directory / "reference.png"
    y, x = np.indices((192, 256))
    gray = np.where((x // 16 + y // 16) % 2, 200, 50).astype(np.uint8)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert cv2.imwrite(str(source), image)
    original = source.read_bytes()
    paths = generate_test_images(source, directory / "first")
    assert source.read_bytes() == original
    return source, image, paths


@pytest.mark.parametrize(
    ("variant", "issue"),
    [
        ("dark", "Low brightness"),
        ("bright", "High brightness"),
        ("low_contrast", "Low contrast"),
        ("blurred", "Blur suspected"),
    ],
)
def test_saved_jpeg_triggers_expected_issue(generated, variant, issue):
    _, _, paths = generated
    image = cv2.imread(str(paths[variant]))
    result = ImageQualityAnalyzer().analyze(image)
    assert issue in result["issues"]
    assert result["enhancement_required"]


def test_haze_and_noise_change_image_statistics(generated):
    _, reference, paths = generated
    analyzer = ImageQualityAnalyzer()
    baseline = analyzer.analyze(reference)
    haze = analyzer.analyze(cv2.imread(str(paths["hazy"])))
    assert haze["contrast"] < baseline["contrast"]
    assert haze["brightness"] > baseline["brightness"]
    noisy = cv2.imread(str(paths["noisy"]))
    # Compare a uniform region inside a square, away from its edges.
    assert noisy[3:13, 3:13, 0].std() > reference[3:13, 3:13, 0].std()


def test_all_six_outputs_are_repeatable(generated, tmp_path):
    source, reference, first = generated
    second = generate_test_images(source, tmp_path)
    assert set(first) == set(second) == {"dark", "bright", "low_contrast", "blurred", "hazy", "noisy"}
    for name, path in second.items():
        assert path.name == f"{name}.jpg"
        assert cv2.imread(str(path)).shape == reference.shape
        assert path.read_bytes() == first[name].read_bytes()


def test_existing_output_is_preserved(generated, tmp_path):
    source, _, _ = generated
    existing = tmp_path / "noisy.jpg"
    existing.write_bytes(b"existing file")
    with pytest.raises(FileExistsError):
        generate_test_images(source, tmp_path)
    assert existing.read_bytes() == b"existing file"
    assert list(tmp_path.iterdir()) == [existing]
    generate_test_images(source, tmp_path, overwrite=True)
    assert cv2.imread(str(existing)) is not None


def test_source_cannot_be_overwritten(generated, tmp_path):
    _, _, paths = generated
    source = tmp_path / "dark.jpg"
    original = paths["dark"].read_bytes()
    source.write_bytes(original)
    with pytest.raises(ValueError):
        generate_test_images(source, tmp_path, overwrite=True)
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("contents", "error"),
    [(None, FileNotFoundError), (b"", ValueError), (b"invalid jpeg", ValueError)],
)
def test_unreadable_source_creates_no_outputs(tmp_path, contents, error):
    source = tmp_path / "sample.jpg"
    if contents is not None:
        source.write_bytes(contents)
    output_dir = tmp_path / "variants"
    with pytest.raises(error):
        generate_test_images(source, output_dir)
    assert not output_dir.exists()
