"""ECAS photometry; V is used as a proxy for ECAS v."""
import numpy as np
import pandas as pd

BANDS = ['s', 'u', 'b', 'v', 'w', 'x', 'p', 'z']

def load_bands(path="data/photometric_bands.csv"):
    bands = pd.read_csv(path)
    bands = bands.set_index("band").loc[list(BANDS)]

    wavelengths = bands["lambda_eff_um"].to_numpy() * 1e-6

    return wavelengths

def load_catalog(path="data/stellar_catalog.csv"):
    return pd.read_csv(path)

def get_star(catalog, star_id):
    matches = catalog.loc[catalog["star_id"] == star_id]

    if len(matches) != 1:
        raise ValueError(f"Expected one star matching {star_id}")

    return matches.iloc[0]

def reconstruct_magnitudes(star):
    v = float(star["V"])

    magnitudes = np.array([
        v + star["s_v"],
        v + star["u_v"],
        v + star["b_v"],
        v,
        v - star["v_w"],
        v - star["v_x"],
        v - star["v_p"],
        v - star["v_z"]
    ], dtype=float)

    return magnitudes

def magnitude_to_flux(magnitude):
    return 10.0 ** (-0.4 * np.asarray(magnitude))

def relative_flux(magnitudes_a, magnitudes_b):
    delta_m = magnitudes_b - magnitudes_a

    return magnitude_to_flux(delta_m)

def get_source_powers(star_a, star_b):
    """We are defining Star A as our reference source, assigning it a normalized power of 1 in each band. 
    Star B's power is calculated relative to Star A in that same band."""
    magnitudes_a = reconstruct_magnitudes(star_a)
    magnitudes_b = reconstruct_magnitudes(star_b)

    power_a = np.ones_like(magnitudes_a)
    power_b = relative_flux(magnitudes_a, magnitudes_b)

    return power_a, power_b