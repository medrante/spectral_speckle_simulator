"""FITS export with explicit nonuniform wavelength metadata."""
from astropy.io import fits
import numpy as np

def save_fits(path, cube, filters, flux_a, flux_b, config):
    primary = fits.PrimaryHDU(cube.astype(np.float32))
    h = primary.header
    h['CTYPE1'] = 'ANGLE-X'
    h['CTYPE2'] = 'ANGLE-Y'
    for axis in (1, 2):
        h[f'CUNIT{axis}'] = 'arcsec'
        h[f'CDELT{axis}'] = config.pixel_scale_arcsec
        h[f'CRPIX{axis}'] = (config.image_pixels + 1) / 2
        h[f'CRVAL{axis}'] = 0.
    h['CTYPE3'] = 'BAND'
    h['BUNIT'] = 'relative power'
    h['STAR_A'] = config.star_a
    h['STAR_B'] = config.star_b
    h['DIAM_M'] = config.diameter_m
    h['SEP_AS'] = config.separation_arcsec
    h['HISTORY'] = 'Primary normalized independently in each band; no absolute radiometry.'
    cols = [fits.Column(name='BAND', format='1A', array=filters['band']),
            fits.Column(name='WAVELENGTH', format='D', unit='m', array=filters['wavelength_um']*1e-6),
            fits.Column(name='FWHM', format='D', unit='um', array=filters['fwhm_um']),
            fits.Column(name='FLUX_A', format='D', array=flux_a),
            fits.Column(name='FLUX_B', format='D', array=flux_b)]
    fits.HDUList([primary, fits.BinTableHDU.from_columns(cols, name='BANDS')]).writeto(path, overwrite=True)
