"""Diffraction-limited propagation on a common angular detector grid."""
import numpy as np
import hcipy as hp
from .sources import point_source, ARCSEC_TO_RAD

def simulate_cube(config, wavelengths, flux_a, flux_b, atmosphere=None):
    pupil = hp.make_pupil_grid(config.pupil_pixels, config.diameter_m)
    aperture = hp.make_circular_aperture(config.diameter_m)(pupil)
    # Focal length = 1 m, so focal coordinates numerically equal radians.
    focal = hp.make_uniform_grid(
        [config.image_pixels, config.image_pixels],
        [
            config.image_pixels * config.pixel_scale_arcsec * ARCSEC_TO_RAD,
            config.image_pixels * config.pixel_scale_arcsec * ARCSEC_TO_RAD
        ]
    )
    propagate = hp.FraunhoferPropagator(pupil, focal, focal_length=1)
    cube = []
    for wavelength, a, b in zip(wavelengths, flux_a, flux_b, strict=True):
        wa = point_source(aperture, pupil, wavelength, a)
        wb = point_source(aperture, pupil, wavelength, b, config.separation_arcsec)
        if atmosphere is not None:
            wa, wb = atmosphere(wa), atmosphere(wb)
        # Independent stars: add intensities, not electric fields.
        image = propagate(wa).intensity + propagate(wb).intensity
        cube.append(np.asarray(image.shaped) * config.pixel_scale_arcsec**2 * ARCSEC_TO_RAD**2)
    return np.stack(cube)
