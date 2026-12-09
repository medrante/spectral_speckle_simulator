"""ECAS photometry; V is used as a proxy for ECAS v."""
import numpy as np
import pandas as pd

BANDS = ['s', 'u', 'b', 'v', 'w', 'x', 'p', 'z']

def reconstruct_magnitudes(catalog):
    mags = catalog[['star_id', 'spectral_type']].copy()
    mags['v'] = catalog['V']
    for band in BANDS[:3]:
        mags[band] = mags['v'] + catalog[f'{band}_v']
    for band in BANDS[4:]:
        mags[band] = mags['v'] - catalog[f'v_{band}']
    return mags[['star_id', 'spectral_type'] + BANDS]

def relative_flux(magnitudes, star_a, star_b):
    """Normalize A independently in each band; preserve B/A contrast."""
    indexed = magnitudes.set_index('star_id')
    a = indexed.loc[star_a, BANDS].to_numpy(dtype=float)
    b = indexed.loc[star_b, BANDS].to_numpy(dtype=float)
    if not np.isfinite([a, b]).all():
        raise ValueError('Selected stars have missing magnitudes')
    return np.ones(len(BANDS)), 10 ** (-0.4 * (b - a))
