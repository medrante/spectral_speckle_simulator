import numpy as np

from src.config import SimulationConfig
from src.optics import build_optical_system
from src.sources import (
    get_star_positions,
    create_stellar_wavefront,
    create_binary_wavefronts
)


def test_star_positions():
    config = SimulationConfig()

    a, b = get_star_positions(config)

    np.testing.assert_allclose(a, [0, 0])

    np.testing.assert_allclose(
        b,
        [config.separation_rad, 0]
    )


def test_wavefront_power():
    config = SimulationConfig()
    pupil, aperture, _ = build_optical_system(config)

    wf = create_stellar_wavefront(
        pupil,
        aperture,
        wavelength=553e-9,
        power=0.5
    )

    assert np.isclose(wf.total_power, 0.5)
    assert np.isclose(wf.wavelength, 553e-9)


def test_on_axis_phase():
    config = SimulationConfig()
    pupil, aperture, _ = build_optical_system(config)

    wf = create_stellar_wavefront(
        pupil,
        aperture,
        wavelength=553e-9,
        power=1.0
    )

    phase = np.angle(wf.electric_field)
    inside = np.asarray(aperture) > 0

    np.testing.assert_allclose(
        phase[inside],
        0,
        atol=1e-12
    )


def test_off_axis_phase():
    config = SimulationConfig()
    pupil, aperture, _ = build_optical_system(config)

    wf = create_stellar_wavefront(
        pupil,
        aperture,
        wavelength=553e-9,
        power=1.0,
        position=(config.separation_rad, 0)
    )

    phase = np.angle(wf.electric_field)
    inside = np.asarray(aperture) > 0

    assert np.std(phase[inside]) > 0


def test_binary_wavefronts():
    config = SimulationConfig()
    pupil, aperture, _ = build_optical_system(config)

    a, b = create_binary_wavefronts(
        config,
        pupil,
        aperture,
        wavelength=553e-9,
        power_a=1.0,
        power_b=0.887
    )

    assert np.isclose(a.total_power, 1.0)
    assert np.isclose(b.total_power, 0.887)

    assert a is not b

    assert a.electric_field.shape == (
        config.pupil_pixels ** 2,
    )