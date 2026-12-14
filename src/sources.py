import numpy as np
import hcipy as hp

from src.config import SimulationConfig

def get_star_positions(config: SimulationConfig):
    """Return stellar angular positions in radians."""

    position_a = (0.0, 0.0)

    if config.star_b_id is None:
        return position_a, None

    separation = config.separation_rad
    angle = np.deg2rad(config.position_angle_deg)

    theta_x = separation * np.cos(angle)
    theta_y = separation * np.sin(angle)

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

    if not np.isfinite(power) or power <= 0:
        raise ValueError("Source power must be positive and finite.")

    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Wavelength must be positive and finite.")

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


def create_system_wavefronts(
    config: SimulationConfig,
    pupil_grid,
    aperture,
    wavelength,
    power_a,
    power_b=0.0
):
    """Generate independent wavefronts for a stellar system."""

    position_a, position_b = get_star_positions(config)

    wavefront_a = create_stellar_wavefront(
        pupil_grid,
        aperture,
        wavelength,
        power_a,
        position_a
    )

    wavefront_b = None

    if config.star_b_id is not None:

        wavefront_b = create_stellar_wavefront(
            pupil_grid,
            aperture,
            wavelength,
            power_b,
            position_b
        )

    elif power_b != 0:
        raise ValueError(
            "Single-star systems cannot have secondary power."
        )

    return wavefront_a, wavefront_b

create_binary_wavefronts = create_system_wavefronts