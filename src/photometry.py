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

    catalog = pd.read_csv(path)

    magnitude_columns = [
        "V",
        "s_v", "u_v", "b_v",
        "v_w", "v_x", "v_p", "v_z",
    ]

    required_columns = [
        "star_id",
        "spectral_type",
        *magnitude_columns,
    ]

    missing_columns = (
        set(required_columns) - set(catalog.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if catalog["star_id"].isna().any():
        raise ValueError("Missing star IDs.")

    if catalog["star_id"].duplicated().any():
        raise ValueError("Duplicate star IDs found.")

    for column in magnitude_columns:
        catalog[column] = pd.to_numeric(
            catalog[column],
            errors="raise",
        )

    if not np.isfinite(
        catalog[magnitude_columns].to_numpy()
    ).all():
        raise ValueError(
            "Catalog contains invalid photometry."
        )

    return catalog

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

def get_source_powers(
    star_a,
    star_b=None,
    normalization="reference_v",
):
    """
    Calculate eight-channel relative source powers.

    different modes so that we can compare results later

    normalization:
        "reference_v":
            Normalize both stars to Star A's V band.

        "per_band":
            Normalize Star A to 1 in every band.

        "none":
            Retain unnormalized magnitude-derived
            relative photometric values.
    """

    magnitudes_a = reconstruct_magnitudes(star_a)

    if star_b is not None:
        magnitudes_b = reconstruct_magnitudes(star_b)

    if normalization == "reference_v":

        reference_mag = float(star_a["V"])

        power_a = magnitude_to_flux(
            magnitudes_a - reference_mag
        )

        if star_b is not None:
            power_b = magnitude_to_flux(
                magnitudes_b - reference_mag
            )

    elif normalization == "per_band":

        power_a = np.ones_like(magnitudes_a)

        if star_b is not None:
            power_b = relative_flux(
                magnitudes_a,
                magnitudes_b,
            )

    elif normalization == "none":

        power_a = magnitude_to_flux(magnitudes_a)

        if star_b is not None:
            power_b = magnitude_to_flux(magnitudes_b)

    else:
        raise ValueError(
            f"Unknown normalization: {normalization}"
        )

    if star_b is None:
        power_b = np.zeros_like(power_a)

    return power_a, power_b