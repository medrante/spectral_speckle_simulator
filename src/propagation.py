import numpy as np
import hcipy as hp

from src.config import SimulationConfig
from src.sources import create_system_wavefronts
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


def form_system_image(
    wavefront_a,
    wavefront_b,
    propagator
):
    """Form an image of mutually incoherent stellar sources."""

    focal_a = propagate_wavefront(
        wavefront_a, propagator
    )

    intensity = focal_a.intensity

    if wavefront_b is not None:

        focal_b = propagate_wavefront(
            wavefront_b, propagator
        )

        intensity = intensity + focal_b.intensity

    return np.asarray(intensity.shaped)

form_binary_image = form_system_image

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
    """Generate a single- or binary-star multispectral cube."""

    # do some input validation!
    wavelengths = np.asarray(wavelengths, dtype=float)
    power_a = np.asarray(power_a, dtype=float)
    power_b = np.asarray(power_b, dtype=float)

    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError(
            "Wavelengths must be a nonempty 1D array."
        )

    if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
        raise ValueError("Invalid wavelengths.")

    if power_a.shape != wavelengths.shape:
        raise ValueError(
            "Star A powers must match wavelengths."
        )

    if power_b.shape != wavelengths.shape:
        raise ValueError(
            "Star B powers must match wavelengths."
        )

    if not np.all(np.isfinite(power_a)) or np.any(power_a <= 0):
        raise ValueError("Invalid primary source powers.")

    if not np.all(np.isfinite(power_b)):
        raise ValueError("Invalid secondary source powers.")

    if config.star_b_id is None:

        if np.any(power_b != 0):
            raise ValueError(
                "Single-star systems require zero secondary power."
            )

    elif np.any(power_b <= 0):

        raise ValueError(
            "Binary systems require positive secondary powers."
        )
    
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

        wf_a, wf_b = create_system_wavefronts(
            config,
            pupil_grid,
            aperture,
            wavelength,
            power_a[i],
            power_b[i]
        )

        if atmosphere is not None:

            wf_a = apply_turbulence(
                wf_a, atmosphere
            )

            if wf_b is not None:

                wf_b = apply_turbulence(
                    wf_b, atmosphere
                )

        cube[i] = form_system_image(
            wf_a,
            wf_b,
            propagator
        )

    return cube