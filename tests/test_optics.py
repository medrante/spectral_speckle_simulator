import numpy as np

from src.config import SimulationConfig
from src.optics import build_optical_system


def test_grid_dimensions():
    config = SimulationConfig()

    pupil_grid, aperture, focal_grid = (
        build_optical_system(config)
    )

    assert pupil_grid.ndim == 2
    assert focal_grid.ndim == 2

    assert pupil_grid.size == config.pupil_pixels ** 2
    assert focal_grid.size == config.image_pixels ** 2


def test_aperture_values():
    config = SimulationConfig()

    _, aperture, _ = build_optical_system(config)

    assert np.all(
        (aperture == 0) | (aperture == 1)
    )

    assert aperture.shaped.shape == (
        config.pupil_pixels,
        config.pupil_pixels
    )


def test_aperture_area():
    config = SimulationConfig()

    pupil_grid, aperture, _ = build_optical_system(config)

    measured_area = np.sum(
        aperture * pupil_grid.weights
    )

    expected_area = (
        np.pi * (config.telescope_diameter / 2) ** 2
    )

    assert np.isclose(
        measured_area,
        expected_area,
        rtol=0.01
    )


def test_focal_plane_sampling():
    config = SimulationConfig()

    _, _, focal_grid = build_optical_system(config)

    np.testing.assert_allclose(
        focal_grid.delta,
        [
            config.pixel_scale_rad,
            config.pixel_scale_rad
        ],
        rtol=1e-8,
        atol=0
    )