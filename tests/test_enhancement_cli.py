import cv2
import numpy as np
import pytest

import enhance_image as cli


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "frame.png"
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[::2] = (70, 110, 150, 40)
    assert cv2.imwrite(str(path), image)
    return path


def test_original_mode_preserves_rgba_and_reports_measurements(source, tmp_path, capsys):
    output = tmp_path / "nested" / "original.png"
    cli.main([str(source), "--mode", "original", "--output", str(output)])
    assert np.array_equal(cv2.imread(str(output), -1), cv2.imread(str(source), -1))
    report = capsys.readouterr().out
    for label in ["Before", "After", "Brightness", "Contrast", "Sharpness",
                  "Issues before", "Issues after", "Methods: none", "Processing time", str(output)]:
        assert label in report


def test_manual_mode_default_path_and_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "OUTPUTS_DIR", tmp_path / "outputs")
    source = tmp_path / "dark.png"
    gray = np.full((64, 64), 30, dtype=np.uint8)
    assert cv2.imwrite(str(source), gray)
    args = [str(source), "--mode", "manual", "--methods", "gamma"]
    cli.main(args)
    output = tmp_path / "outputs" / "images" / "dark_manual.png"
    saved = cv2.imread(str(output), -1)
    assert saved.shape == gray.shape
    assert saved.mean() > gray.mean()
    previous = output.read_bytes()
    with pytest.raises(SystemExit) as failure:
        cli.main(args)
    assert failure.value.code == 1
    assert output.read_bytes() == previous
    cli.main([*args, "--overwrite"])
    assert output.read_bytes() == previous


def test_input_cannot_be_replaced_via_alias(source, tmp_path):
    alias = tmp_path / "alias.png"
    alias.hardlink_to(source)
    original = source.read_bytes()
    with pytest.raises(SystemExit) as failure:
        cli.main([str(source), "--output", str(alias), "--overwrite"])
    assert failure.value.code == 1
    assert source.read_bytes() == alias.read_bytes() == original


def test_corrupt_input_reports_error(tmp_path, capsys):
    source = tmp_path / "broken.jpg"
    source.write_bytes(b"not an image")
    output = tmp_path / "enhanced.png"
    with pytest.raises(SystemExit) as failure:
        cli.main([str(source), "--output", str(output)])
    assert failure.value.code == 1
    assert "decode" in capsys.readouterr().err
    assert not output.exists()
