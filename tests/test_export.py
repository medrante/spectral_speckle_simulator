import numpy as np
import pytest
from astropy.io import fits

from src.config import SimulationConfig
from src.photometry import load_bands
from src.export import save_fits


def setup_export(tmp_path):

    config = SimulationConfig(
        image_pixels=16,
        num_exposures=2
    )

    wavelengths = load_bands()

    times = np.array([0.0, 0.005])

    data = np.ones(
        (2, 8, 16, 16),
        dtype=np.float32
    )

    power_a = np.ones(8)
    power_b = np.full(8, 0.5)

    filename = save_fits(
        tmp_path / "test.fits",
        data,
        config,
        wavelengths,
        times,
        power_a,
        power_b
    )

    return filename, config, data, wavelengths, times


def test_fits_creation(tmp_path):

    filename, _, _, _, _ = setup_export(tmp_path)

    assert filename.exists()

    with fits.open(filename) as hdul:

        assert len(hdul) == 5

        assert hdul[0].data.shape == (2, 8, 16, 16)


def test_data_roundtrip(tmp_path):

    filename, _, data, _, _ = setup_export(tmp_path)

    with fits.open(filename) as hdul:

        np.testing.assert_array_equal(
            hdul[0].data,
            data
        )


def test_wavelength_metadata(tmp_path):

    filename, _, _, wavelengths, _ = (
        setup_export(tmp_path)
    )

    with fits.open(filename) as hdul:

        saved = hdul["WAVELENGTHS"].data[
            "WAVELENGTH"
        ]

        np.testing.assert_allclose(
            saved,
            wavelengths * 1e9
        )


def test_time_metadata(tmp_path):

    filename, _, _, _, times = setup_export(tmp_path)

    with fits.open(filename) as hdul:

        np.testing.assert_allclose(
            hdul["TIMES"].data["TIME"],
            times
        )


def test_spatial_metadata(tmp_path):

    filename, config, _, _, _ = setup_export(tmp_path)

    with fits.open(filename) as hdul:

        header = hdul[0].header

        assert header["NAXIS"] == 4

        assert header["NAXIS1"] == 16
        assert header["NAXIS2"] == 16
        assert header["NAXIS3"] == 8
        assert header["NAXIS4"] == 2

        assert np.isclose(
            header["CDELT1"],
            config.pixel_scale_arcsec
        )

        assert header["CRPIX1"] == 8.5


def test_source_metadata(tmp_path):

    filename, config, _, _, _ = setup_export(tmp_path)

    with fits.open(filename) as hdul:

        sources = hdul["SOURCES"].data

        assert len(sources) == 2

        assert np.isclose(sources["X"][0], 0)

        assert np.isclose(
            sources["X"][1],
            config.separation_arcsec
        )

        np.testing.assert_allclose(
            hdul["SOURCE_POWERS"].data["POWER_B"],
            np.full(8, 0.5)
        )


def test_invalid_shape(tmp_path):

    config = SimulationConfig(image_pixels=16)

    with pytest.raises(ValueError):

        save_fits(
            tmp_path / "invalid.fits",
            np.ones((8, 16, 16)),
            config,
            load_bands(),
            np.array([0.0]),
            np.ones(8),
            np.ones(8)
        )