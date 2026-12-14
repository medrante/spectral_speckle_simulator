
import numpy as np
import pytest

from src.photometry import (
    load_bands,
    load_catalog,
    get_star,
    reconstruct_magnitudes,
    magnitude_to_flux,
    relative_flux,
    get_source_powers
)

def test_full_catalog():

    catalog = load_catalog()

    assert len(catalog) == 50
    assert catalog["star_id"].is_unique

def test_retrieve_all_stars():

    catalog = load_catalog()

    for star_id in catalog["star_id"]:

        star = get_star(catalog, star_id)

        assert star["star_id"] == star_id

def test_single_star_powers():

    catalog = load_catalog()
    star = get_star(catalog, "SA94_06")

    power_a, power_b = get_source_powers(star)

    assert power_a.shape == (8,)
    assert power_b.shape == (8,)

    assert np.all(power_a > 0)
    assert np.all(power_b == 0)

def test_reference_v_normalization():

    catalog = load_catalog()
    star = get_star(catalog, "SA94_06")

    power_a, _ = get_source_powers(star)

    assert power_a[3] == pytest.approx(1.0)
    assert not np.allclose(power_a, 1.0)

def test_binary_contrast_preserved():

    catalog = load_catalog()

    star_a = get_star(catalog, "SA94_06")
    star_b = get_star(catalog, "SA94_07")

    a_old, b_old = get_source_powers(
        star_a,
        star_b,
        normalization="per_band",
    )

    a_new, b_new = get_source_powers(
        star_a,
        star_b,
        normalization="reference_v",
    )

    assert np.allclose(
        b_old / a_old,
        b_new / a_new,
    )

def test_all_stellar_powers():

    catalog = load_catalog()

    for _, star in catalog.iterrows():

        power_a, power_b = get_source_powers(star)

        assert power_a.shape == (8,)
        assert np.all(np.isfinite(power_a))
        assert np.all(power_a > 0)
        assert np.all(power_b == 0)

def test_wavelengths():
    wavelengths = load_bands()

    assert wavelengths.shape == (8,)
    assert np.all(wavelengths > 0)
    assert np.all(np.diff(wavelengths) > 0)
    assert np.isclose(wavelengths[0], 335e-9)


def test_reconstruct_magnitudes():
    catalog = load_catalog()
    star = get_star(catalog, "SA94_06")

    expected = np.array([
        8.369, 8.351, 8.546, 8.725,
        8.815, 8.835, 8.874, 8.887
    ])

    np.testing.assert_allclose(
        reconstruct_magnitudes(star),
        expected
    )


def test_magnitude_to_flux():
    assert np.isclose(magnitude_to_flux(0), 1.0)
    assert np.isclose(magnitude_to_flux(5), 0.01)
    assert np.isclose(magnitude_to_flux(-5), 100.0)


def test_equal_magnitudes():
    a = np.array([8.0, 9.0, 10.0])
    b = a.copy()

    np.testing.assert_allclose(
        relative_flux(a, b),
        np.ones(3)
    )