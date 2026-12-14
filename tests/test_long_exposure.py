
import numpy as np
import pytest

from unittest.mock import patch

from src.config import SimulationConfig

from src.long_exposure import (
    get_long_exposure_times,
    simulate_long_exposure_cube
)


# =================================================
# 1. Test temporal sampling
# =================================================

def test_long_exposure_times():
    """Verify midpoint sampling over the exposure duration."""

    config = SimulationConfig(
        long_exposure_time=2.0,
        long_exposure_time_step=0.005
    )

    times = get_long_exposure_times(config)

    assert len(times) == 400

    assert np.isclose(times[0], 0.0025)

    assert np.isclose(times[-1], 1.9975)

    np.testing.assert_allclose(
        np.diff(times),
        0.005
    )


# =================================================
# 2. Test invalid exposure parameters
# =================================================

@pytest.mark.parametrize(
    "duration, step",
    [
        (0.0, 0.005),
        (-1.0, 0.005),
        (2.0, 0.0),
        (2.0, -0.005)
    ]
)
def test_invalid_exposure_parameters(duration, step):
    """Reject invalid integration durations and time steps."""

    config = SimulationConfig(
        long_exposure_time=duration,
        long_exposure_time_step=step
    )

    with pytest.raises(ValueError):

        get_long_exposure_times(config)


# =================================================
# 3. Test temporal averaging
# =================================================

def test_temporal_average():
    """Verify that instantaneous intensities are averaged."""

    config = SimulationConfig(
        enable_turbulence=True,
        long_exposure_time=0.015,
        long_exposure_time_step=0.005,
        image_pixels=4
    )

    wavelengths = np.array([553e-9])

    # Artificial instantaneous intensity cubes.

    frames = [
        np.ones((1, 4, 4)),
        np.ones((1, 4, 4)) * 2,
        np.ones((1, 4, 4)) * 3
    ]

    with (
        patch(
            "src.long_exposure.create_atmosphere"
        ) as mock_atmosphere,

        patch(
            "src.long_exposure.evolve_atmosphere"
        ) as mock_evolve,

        patch(
            "src.long_exposure.generate_multispectral_cube",
            side_effect=frames
        ) as mock_propagation
    ):

        result = simulate_long_exposure_cube(
            config,
            pupil=None,
            aperture=None,
            focal=None,
            propagator=None,
            wavelengths=wavelengths,
            power_a=np.ones(1),
            power_b=np.zeros(1)
        )

    # Validate output dimensions and data type.

    assert result.shape == (1, 4, 4)

    assert result.dtype == np.float32

    # Expected temporal average: (1 + 2 + 3) / 3 = 2.

    np.testing.assert_allclose(
        result,
        2.0
    )

    # Verify atmosphere is initialized only once.

    mock_atmosphere.assert_called_once()

    # Verify one atmospheric evolution and
    # propagation per temporal sample.

    assert mock_evolve.call_count == 3

    assert mock_propagation.call_count == 3

    # Validate numerical output.

    assert np.all(np.isfinite(result))

    assert np.all(result >= 0)


# =================================================
# 4. Test disabled atmospheric turbulence
# =================================================

def test_disabled_turbulence():
    """Verify that disabling turbulence returns a clean cube."""

    config = SimulationConfig(
        enable_turbulence=False,
        image_pixels=4
    )

    clean = np.ones(
        (1, 4, 4),
        dtype=np.float32
    )

    with (
        patch(
            "src.long_exposure.create_atmosphere"
        ) as mock_atmosphere,

        patch(
            "src.long_exposure.evolve_atmosphere"
        ) as mock_evolve,

        patch(
            "src.long_exposure.generate_multispectral_cube",
            return_value=clean
        ) as mock_propagation
    ):

        result = simulate_long_exposure_cube(
            config,
            pupil=None,
            aperture=None,
            focal=None,
            propagator=None,
            wavelengths=np.array([553e-9]),
            power_a=np.ones(1),
            power_b=np.zeros(1)
        )

    # No atmospheric computation should occur.

    mock_atmosphere.assert_not_called()

    mock_evolve.assert_not_called()

    # Only one diffraction-limited propagation is needed.

    mock_propagation.assert_called_once()

    assert mock_propagation.call_args.kwargs[
        "atmosphere"
    ] is None

    # The output should equal the original clean cube.

    np.testing.assert_array_equal(
        result,
        clean
    )