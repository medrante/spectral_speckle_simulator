import numpy as np
import hcipy as hp

from src.config import SimulationConfig


def create_atmosphere(config: SimulationConfig, pupil_grid):
    """Create a single frozen-flow atmospheric layer."""

    if not config.enable_turbulence:
        return None

    cn_squared = hp.Cn_squared_from_fried_parameter(
        config.fried_parameter,
        config.reference_wavelength
    )

    layer = hp.InfiniteAtmosphericLayer(
        pupil_grid,
        Cn_squared=cn_squared,
        L0=config.outer_scale,
        velocity=[config.wind_speed, 0.0],
        seed=config.random_seed
    )

    return layer


def evolve_atmosphere(layer, time):
    """Evolve the atmospheric layer to an absolute time."""

    if layer is not None:
        layer.evolve_until(time)


def apply_turbulence(wavefront, layer):
    """Apply atmospheric phase distortion to a wavefront.
    This is equivalent to multiplying the electric field by the atmospheric phase factor"""

    if layer is None:
        return wavefront.copy()

    return layer.forward(wavefront)


def get_atmospheric_phase(layer, wavelength):
    """Retrieve the atmospheric phase at a given wavelength."""

    if layer is None:
        raise ValueError("Atmospheric turbulence is disabled.")

    return layer.phase_for(wavelength)