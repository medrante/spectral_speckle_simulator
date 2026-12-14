import numpy as np

from src.config import SimulationConfig


def test_angular_conversion():
    config = SimulationConfig()

    assert np.isclose(
        config.separation_rad,
        4.848136811e-7
    )


def test_field_of_view():
    config = SimulationConfig()

    assert np.isclose(
        config.field_of_view_arcsec,
        1.536
    )


def test_fried_parameter():
    config = SimulationConfig()

    assert np.isclose(
        config.fried_parameter,
        0.11178,
        rtol=1e-3
    )


def test_nyquist_sampling():
    config = SimulationConfig()

    shortest_wavelength = 335e-9

    nyquist_limit = (
        shortest_wavelength
        / (2 * config.telescope_diameter)
    )

    assert config.pixel_scale_rad <= nyquist_limit

def test_diffraction_scale():

    config = SimulationConfig()

    assert np.isclose(
        config.diffraction_scale_arcsec,
        0.07407,
        rtol=1e-3
    )


def test_separation_lod():

    config = SimulationConfig()

    assert np.isclose(
        config.separation_lod,
        1.35,
        rtol=1e-3
    )


def test_separation_bounds():

    config = SimulationConfig()

    assert np.isclose(
        config.min_separation_arcsec,
        0.01852,
        rtol=1e-3
    )

    assert np.isclose(
        config.max_separation_arcsec,
        0.29628,
        rtol=1e-3
    )