
import numpy as np

from src.photometry import (
    load_bands,
    load_catalog,
    get_star,
    reconstruct_magnitudes,
    magnitude_to_flux,
    relative_flux,
    get_source_powers
)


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


def test_source_powers():
    catalog = load_catalog()

    star_a = get_star(catalog, "SA94_06")
    star_b = get_star(catalog, "SA94_07")

    a, b = get_source_powers(star_a, star_b)

    assert a.shape == (8,)
    assert b.shape == (8,)

    np.testing.assert_allclose(a, np.ones(8))

    assert np.all(b > 0)
    assert b[0] < a[0]
    assert b[-1] > a[-1]

    assert np.isclose(b[3], 10 ** (-0.4 * 0.130))
