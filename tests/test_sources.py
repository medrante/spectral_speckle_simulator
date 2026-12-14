import numpy as np
import pytest
import hcipy as hp

from src.config import SimulationConfig
from src.optics import build_optical_system

from src.sources import (
    get_star_positions,
    create_stellar_wavefront,
    create_system_wavefronts,
)


@pytest.fixture
def pupil_setup():

    config = SimulationConfig()

    pupil_grid = hp.make_pupil_grid(
        config.pupil_pixels,
        diameter=config.telescope_diameter
    )

    aperture = hp.make_circular_aperture(
        config.telescope_diameter
    )(pupil_grid)

    return pupil_grid, aperture

def test_single_star_position():

    config = SimulationConfig(
        star_b_id=None,
        separation_arcsec=0.0
    )

    position_a, position_b = get_star_positions(config)

    assert position_a == (0.0, 0.0)
    assert position_b is None

def test_binary_separation():

    config = SimulationConfig(
        separation_arcsec=0.10,
        position_angle_deg=45.0
    )

    position_a, position_b = get_star_positions(config)

    separation = np.hypot(
        position_b[0] - position_a[0],
        position_b[1] - position_a[1]
    )

    assert separation == pytest.approx(
        config.separation_rad
    )

def test_binary_position_angle():

    config = SimulationConfig(
        separation_arcsec=0.10,
        position_angle_deg=90.0
    )

    _, position_b = get_star_positions(config)

    assert position_b[0] == pytest.approx(
        0.0, abs=1e-15
    )

    assert position_b[1] == pytest.approx(
        config.separation_rad
    )

def test_stellar_wavefront_power(pupil_setup):

    pupil_grid, aperture = pupil_setup

    wavefront = create_stellar_wavefront(
        pupil_grid,
        aperture,
        wavelength=553e-9,
        power=2.5
    )

    assert wavefront.total_power == pytest.approx(2.5)

def test_single_system_wavefronts(pupil_setup):

    pupil_grid, aperture = pupil_setup

    config = SimulationConfig(
        star_b_id=None,
        separation_arcsec=0.0
    )

    wavefront_a, wavefront_b = create_system_wavefronts(
        config,
        pupil_grid,
        aperture,
        wavelength=553e-9,
        power_a=1.5,
        power_b=0.0
    )

    assert wavefront_a is not None
    assert wavefront_b is None

    assert wavefront_a.total_power == pytest.approx(1.5)

def test_binary_system_wavefronts(pupil_setup):

    pupil_grid, aperture = pupil_setup

    config = SimulationConfig()

    wavefront_a, wavefront_b = create_system_wavefronts(
        config,
        pupil_grid,
        aperture,
        wavelength=553e-9,
        power_a=1.5,
        power_b=0.5
    )

    assert wavefront_a is not None
    assert wavefront_b is not None

    assert wavefront_a.total_power == pytest.approx(1.5)
    assert wavefront_b.total_power == pytest.approx(0.5)


@pytest.mark.parametrize("power", [-1.0, 0.0, np.nan])
def test_invalid_source_power(pupil_setup, power):

    pupil_grid, aperture = pupil_setup

    with pytest.raises(ValueError):

        create_stellar_wavefront(
            pupil_grid,
            aperture,
            wavelength=553e-9,
            power=power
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
