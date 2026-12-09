"""Generate tilted plane waves for independent point sources."""
import numpy as np
import hcipy as hp

ARCSEC_TO_RAD = np.pi / (180 * 3600)

def point_source(aperture, pupil_grid, wavelength_m, power, x_arcsec=0, y_arcsec=0):
    theta_x = x_arcsec * ARCSEC_TO_RAD
    theta_y = y_arcsec * ARCSEC_TO_RAD
    phase = 2 * np.pi / wavelength_m * (pupil_grid.x * theta_x + pupil_grid.y * theta_y)
    field = hp.Field(aperture * np.exp(1j * phase), pupil_grid)
    wavefront = hp.Wavefront(field, wavelength_m)
    wavefront.total_power = float(power)
    return wavefront
