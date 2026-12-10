import numpy as np
import hcipy as hp

from src.config import SimulationConfig
from src.sources import create_binary_wavefronts
from src.atmosphere import apply_turbulence


def create_propagator(pupil_grid, focal_grid):
    """Create a Fraunhofer propagator."""

    propagator = hp.FraunhoferPropagator(
        pupil_grid,
        focal_grid,
        focal_length=1.0
    )

    return propagator


def propagate_wavefront(wavefront, propagator):
    """Propagate a stellar wavefront to the focal plane."""

    focal_wavefront = propagator.forward(wavefront)

    return focal_wavefront


def form_binary_image(wavefront_a, wavefront_b, propagator):
    """Form an image of two mutually incoherent stars."""

    focal_a = propagate_wavefront(
        wavefront_a, propagator
    )

    focal_b = propagate_wavefront(
        wavefront_b, propagator
    )

    intensity = focal_a.intensity + focal_b.intensity

    return np.asarray(intensity.shaped)


def generate_multispectral_cube(
    config: SimulationConfig,
    pupil_grid,
    aperture,
    focal_grid,
    wavelengths,
    power_a,
    power_b,
    atmosphere=None,
    propagator=None
):
    """Generate one multispectral image cube."""

    if propagator is None:
        propagator = create_propagator(
            pupil_grid, focal_grid
        )

    cube = np.zeros(
        (
            len(wavelengths),
            config.image_pixels,
            config.image_pixels
        ),
        dtype=np.float32
    )

    for i, wavelength in enumerate(wavelengths):

        wf_a, wf_b = create_binary_wavefronts(
            config,
            pupil_grid,
            aperture,
            wavelength,
            power_a[i],
            power_b[i]
        )

        if atmosphere is not None:

            wf_a = apply_turbulence(wf_a, atmosphere)
            wf_b = apply_turbulence(wf_b, atmosphere)

        cube[i] = form_binary_image(
            wf_a,
            wf_b,
            propagator
        )

    return cube