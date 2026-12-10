import numpy as np
import pytest

from src.config import SimulationConfig
from src.optics import build_optical_system
from src.detector import (
    intensity_to_pixel_power,
    detect,
    get_total_detected_power
)


def setup_detector():

    config = SimulationConfig(image_pixels=32)

    _, _, focal = build_optical_system(config)

    return config, focal


def test_pixel_power_conversion():

    config, focal = setup_detector()

    intensity = np.ones(
        (config.image_pixels, config.image_pixels)
    )

    result = intensity_to_pixel_power(
        intensity, focal
    )

    np.testing.assert_allclose(
        result,
        intensity * config.pixel_scale_rad**2,
        rtol=1e-8,
        atol=0
    )


def test_detector_shape_and_dtype():

    config, focal = setup_detector()

    intensity = np.ones(
        (8, config.image_pixels, config.image_pixels)
    )

    result = detect(intensity, focal)

    assert result.shape == intensity.shape
    assert result.dtype == np.float32


def test_temporal_cube():

    config, focal = setup_detector()

    intensity = np.ones(
        (20, 8, config.image_pixels, config.image_pixels)
    )

    result = detect(intensity, focal)

    assert result.shape == intensity.shape

    total_power = get_total_detected_power(result)

    assert total_power.shape == (20, 8)


def test_total_detected_power():

    data = np.ones((8, 32, 32))

    power = get_total_detected_power(data)

    np.testing.assert_allclose(
        power,
        np.full(8, 32 * 32)
    )


def test_invalid_image_shape():

    _, focal = setup_detector()

    with pytest.raises(ValueError):
        detect(np.ones((16, 16)), focal)