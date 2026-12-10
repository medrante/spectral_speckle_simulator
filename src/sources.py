import numpy as np
import hcipy as hp

from src.config import SimulationConfig

def get_star_positions(config: SimulationConfig):
    """Return the angular positions of both stars in radians."""

    separation = config.separation_rad
    angle = np.deg2rad(config.position_angle_deg)

    theta_x = separation * np.cos(angle)
    theta_y = separation * np.sin(angle)

    position_a = (0.0, 0.0)
    position_b = (theta_x, theta_y)

    return position_a, position_b


def create_stellar_wavefront(
    pupil_grid,
    aperture,
    wavelength,
    power,
    position=(0.0, 0.0)
):
    """Generate a tilted stellar wavefront at one wavelength."""

    theta_x, theta_y = position

    k = 2 * np.pi / wavelength

    phase = k * (
        pupil_grid.x * theta_x
        + pupil_grid.y * theta_y
    )

    electric_field = hp.Field(
        aperture * np.exp(1j * phase),
        pupil_grid
    )

    wavefront = hp.Wavefront(
        electric_field,
        wavelength=wavelength
    )

    wavefront.total_power = power

    return wavefront


def create_binary_wavefronts(
    config: SimulationConfig,
    pupil_grid,
    aperture,
    wavelength,
    power_a,
    power_b
):
    """Generate separate wavefronts for both stellar sources.
    The two stars are two separate sources and will be kept separate 
    until propagated through the same telescope"""

    position_a, position_b = get_star_positions(config)

    wavefront_a = create_stellar_wavefront(
        pupil_grid,
        aperture,
        wavelength,
        power_a,
        position_a
    )

    wavefront_b = create_stellar_wavefront(
        pupil_grid,
        aperture,
        wavelength,
        power_b,
        position_b
    )

    return wavefront_a, wavefront_b
