"""
Test common utilities.
"""

import pytest

from fast_plate_ocr.core.utils import safe_write


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_safe_write_removes_partial_file(tmp_path, error):
    target = tmp_path / "model.onnx"
    with pytest.raises(error), safe_write(target, mode="wb") as f:
        f.write(b"partial")
        raise error
    assert not target.exists()


def test_safe_write_keeps_complete_file(tmp_path):
    target = tmp_path / "model.onnx"
    with safe_write(target, mode="wb") as f:
        f.write(b"complete")
    assert target.read_bytes() == b"complete"
