import numpy as np
import pytest

from src.config import SimulationConfig
from src.optics import build_optical_system
from src.detector import (
    detect,
    intensity_to_pixel_power,
    get_total_detected_power,
    get_captured_power_fraction,
    validate_captured_power,
    summarize_captured_power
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


# Captured-power diagnostics
def test_captured_fraction_full_power():

    cube = np.ones((8, 4, 4))

    expected_power = np.full(8, 16.0)

    fraction = get_captured_power_fraction(
        cube,
        expected_power
    )

    assert fraction.shape == (8,)

    np.testing.assert_allclose(
        fraction,
        np.ones(8)
    )


def test_captured_fraction_partial_power():

    cube = np.ones((8, 4, 4))

    expected_power = np.full(8, 20.0)

    fraction = get_captured_power_fraction(
        cube,
        expected_power
    )

    np.testing.assert_allclose(
        fraction,
        np.full(8, 0.8)
    )


def test_captured_fraction_spectral_variation():

    expected_power = np.linspace(
        1.0, 2.0, 8
    )

    true_fraction = np.linspace(
        0.5, 1.0, 8
    )

    cube = np.ones((8, 4, 4))

    cube *= (
        expected_power * true_fraction
    )[:, None, None] / 16

    fraction = get_captured_power_fraction(
        cube,
        expected_power
    )

    np.testing.assert_allclose(
        fraction,
        true_fraction
    )


def test_captured_fraction_temporal_sequence():

    cube = np.ones((8, 4, 4))

    data = np.stack([
        cube * 0.5,
        cube * 0.75,
        cube
    ])

    expected_power = np.full(8, 16.0)

    fraction = get_captured_power_fraction(
        data,
        expected_power
    )

    assert fraction.shape == (3, 8)

    np.testing.assert_allclose(
        fraction[0],
        np.full(8, 0.5)
    )

    np.testing.assert_allclose(
        fraction[1],
        np.full(8, 0.75)
    )

    np.testing.assert_allclose(
        fraction[2],
        np.ones(8)
    )


def test_invalid_spectral_dimensions():

    cube = np.ones((8, 4, 4))

    with pytest.raises(
        ValueError,
        match="Spectral dimensions"
    ):

        get_captured_power_fraction(
            cube,
            np.ones(7)
        )


@pytest.mark.parametrize(
    "invalid_power",
    [0.0, -1.0, np.nan, np.inf]
)
def test_invalid_expected_power(invalid_power):

    cube = np.ones((8, 4, 4))

    expected_power = np.ones(8)

    expected_power[0] = invalid_power

    with pytest.raises(ValueError):

        get_captured_power_fraction(
            cube,
            expected_power
        )


@pytest.mark.parametrize(
    "invalid_value",
    [-1.0, np.nan, np.inf]
)
def test_invalid_detector_data(invalid_value):

    cube = np.ones((8, 4, 4))

    cube[0, 0, 0] = invalid_value

    with pytest.raises(ValueError):

        get_captured_power_fraction(
            cube,
            np.ones(8)
        )

# Power validation
def test_ground_truth_conservation():

    validate_captured_power(
        np.ones(8),
        product_type="ground_truth"
    )


def test_ground_truth_conservation_failure():

    with pytest.raises(
        RuntimeError,
        match="does not conserve"
    ):

        validate_captured_power(
            np.full(8, 0.9),
            product_type="ground_truth"
        )


def test_finite_detector_power_loss():

    validate_captured_power(
        np.full(8, 0.6),
        product_type="long_exposure"
    )


def test_excess_power_warning():

    with pytest.warns(
        RuntimeWarning,
        match="exceeds input power"
    ):

        validate_captured_power(
            np.full(8, 1.2),
            product_type="diffraction_limited"
        )


def test_zero_power_warning():

    fraction = np.ones(8)

    fraction[0] = 0

    with pytest.warns(
        RuntimeWarning,
        match="zero captured power"
    ):

        validate_captured_power(
            fraction,
            product_type="speckle"
        )


# Power statistics
def test_static_power_summary():

    cube = np.ones((8, 4, 4))

    summary = summarize_captured_power(
        cube,
        expected_power=np.full(8, 20.0)
    )

    np.testing.assert_allclose(
        summary["captured_power"],
        np.full(8, 16.0)
    )

    np.testing.assert_allclose(
        summary["mean_fraction"],
        np.full(8, 0.8)
    )

    np.testing.assert_allclose(
        summary["std_fraction"],
        np.zeros(8)
    )

    np.testing.assert_allclose(
        summary["min_fraction"],
        summary["max_fraction"]
    )


def test_temporal_power_summary():

    cube = np.ones((8, 4, 4))

    data = np.stack([
        cube * 0.5,
        cube * 0.75,
        cube
    ])

    summary = summarize_captured_power(
        data,
        expected_power=np.full(8, 16.0)
    )

    assert summary["fraction"].shape == (3, 8)

    np.testing.assert_allclose(
        summary["mean_fraction"],
        np.full(8, 0.75)
    )

    np.testing.assert_allclose(
        summary["min_fraction"],
        np.full(8, 0.5)
    )

    np.testing.assert_allclose(
        summary["max_fraction"],
        np.ones(8)
    )

    expected_std = np.std(
        [0.5, 0.75, 1.0]
    )

    np.testing.assert_allclose(
        summary["std_fraction"],
        np.full(8, expected_std)
    )
