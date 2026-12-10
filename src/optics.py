
import hcipy as hp

from src.config import SimulationConfig


def create_pupil_grid(config: SimulationConfig):
    """Create a Cartesian grid representing the telescope pupil.
    the spatial sampling interval = telescope diameter/# of pixels along an axis"""

    pupil_grid = hp.make_pupil_grid(
        config.pupil_pixels,
        diameter=config.telescope_diameter
    )

    return pupil_grid


def create_aperture(config: SimulationConfig, pupil_grid):
    """Create an unobstructed circular telescope aperture."""

    aperture_function = hp.make_circular_aperture(
        config.telescope_diameter
    )

    aperture = aperture_function(pupil_grid)

    return aperture


def create_focal_grid(config: SimulationConfig):
    """Create a fixed angular focal plane grid."""

    focal_grid = hp.make_uniform_grid(
        dims=[config.image_pixels, config.image_pixels],
        extent=[
            config.image_pixels * config.pixel_scale_rad,
            config.image_pixels * config.pixel_scale_rad
        ]
    )

    return focal_grid


def build_optical_system(config: SimulationConfig):
    """Construct the pupil grid, aperture, and focal grid.
    using this because we want the grid to remain fixed in angular coordinates
    across nall wavelengths"""

    pupil_grid = create_pupil_grid(config)

    aperture = create_aperture(config, pupil_grid)

    focal_grid = create_focal_grid(config)

    return pupil_grid, aperture, focal_grid