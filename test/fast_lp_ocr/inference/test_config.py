"""
Tests for the inference plate config.
"""

from pathlib import Path

import numpy as np
import pytest

from fast_plate_ocr.core.process import resize_image
from fast_plate_ocr.core.types import ImageColorMode
from fast_plate_ocr.inference.config import PlateConfig


@pytest.mark.parametrize(
    "image_color_mode, shape, expected_pixel",
    [
        ("rgb", (20, 20, 3), [10, 20, 30]),
        ("grayscale", (20, 20), [10]),
    ],
)
def test_from_yaml_padding_color_list(
    tmp_path: Path, image_color_mode: ImageColorMode, shape: tuple[int, ...], expected_pixel: list[int]
) -> None:
    config_path = tmp_path / "plate_config.yaml"
    config_path.write_text(
        "max_plate_slots: 7\n"
        "alphabet: 'AB_'\n"
        "pad_char: '_'\n"
        "img_height: 64\n"
        "img_width: 128\n"
        "keep_aspect_ratio: true\n"
        f"image_color_mode: {image_color_mode}\n"
        "padding_color: [10, 20, 30]\n",
        encoding="utf-8",
    )

    config = PlateConfig.from_yaml(config_path)
    img = resize_image(
        np.zeros(shape, dtype=np.uint8),
        config.img_height,
        config.img_width,
        image_color_mode=config.image_color_mode,
        keep_aspect_ratio=config.keep_aspect_ratio,
        padding_color=config.padding_color,
    )

    assert config.padding_color == (10, 20, 30)
    assert img[0, 0].tolist() == expected_pixel
