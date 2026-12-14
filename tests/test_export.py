
import numpy as np
import pytest

from astropy.io import fits

from src.config import SimulationConfig
from src.photometry import BANDS, load_bands

from src.export import (
    create_header,
    create_source_hdu,
    save_fits
)


# =================================================
# Shared fixtures
# =================================================

@pytest.fixture
def config():

    return SimulationConfig(
        star_a_id="SA94_06",
        star_b_id="SA94_07",

        image_pixels=16,
        separation_arcsec=0.10,
        position_angle_deg=0.0,

        enable_turbulence=True,

        num_exposures=2,
        exposure_time=0.005,

        long_exposure_time=0.015,
        long_exposure_time_step=0.005
    )


@pytest.fixture
def wavelengths():

    return load_bands()


@pytest.fixture
def powers():

    power_a = np.linspace(0.5, 2.0, 8)
    power_b = power_a * 0.5

    return power_a, power_b


@pytest.fixture
def cube(config):

    rng = np.random.default_rng(42)

    return rng.random(
        (8, config.image_pixels, config.image_pixels)
    ).astype(np.float32)


# =================================================
# 1. Three-dimensional FITS products
# =================================================

@pytest.mark.parametrize(
    "product_type",
    [
        "ground_truth",
        "diffraction_limited",
        "long_exposure"
    ]
)
def test_export_3d(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube,
    product_type
):

    power_a, power_b = powers

    filename = save_fits(
        filename=tmp_path / f"{product_type}.fits",
        data=cube,
        config=config,
        wavelengths=wavelengths,
        power_a=power_a,
        power_b=power_b,
        product_type=product_type
    )

    assert filename.exists()

    with fits.open(filename, checksum=True) as hdul:

        hdul.verify("exception")

        assert hdul[0].data.shape == (8, 16, 16)

        np.testing.assert_array_equal(
            hdul[0].data,
            cube
        )

        header = hdul[0].header

        assert header["NAXIS"] == 3
        assert header["NAXIS1"] == 16
        assert header["NAXIS2"] == 16
        assert header["NAXIS3"] == 8

        assert header["PRODTYPE"] == product_type

        assert "CTYPE4" not in header

        assert "WAVELENGTHS" in hdul
        assert "SOURCES" in hdul
        assert "SOURCE_POWERS" in hdul

        assert "TIMES" not in hdul

        assert len(hdul) == 4


# =================================================
# 2. Four-dimensional speckle export
# =================================================

def test_export_speckle(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    data = np.stack([cube, cube * 2])

    times = np.array([0.0, 0.005])

    filename = save_fits(
        filename=tmp_path / "speckle.fits",
        data=data,
        config=config,
        wavelengths=wavelengths,
        times=times,
        power_a=power_a,
        power_b=power_b,
        product_type="speckle"
    )

    with fits.open(filename, checksum=True) as hdul:

        assert hdul[0].data.shape == (2, 8, 16, 16)

        np.testing.assert_array_equal(
            hdul[0].data,
            data
        )

        header = hdul[0].header

        assert header["NAXIS"] == 4
        assert header["NAXIS4"] == 2

        assert header["CTYPE4"] == "TIME"

        assert header["SNAPSHOT"]

        assert np.isclose(
            header["CADENCE"],
            config.exposure_time
        )

        np.testing.assert_allclose(
            hdul["TIMES"].data["TIME"],
            times
        )

        assert len(hdul) == 5


# =================================================
# 3. Wavelength and stellar power metadata
# =================================================

def test_spectral_metadata(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    filename = save_fits(
        filename=tmp_path / "spectral.fits",
        data=cube,
        config=config,
        wavelengths=wavelengths,
        power_a=power_a,
        power_b=power_b,
        product_type="diffraction_limited"
    )

    with fits.open(filename) as hdul:

        wavelength_table = hdul["WAVELENGTHS"].data

        np.testing.assert_allclose(
            wavelength_table["WAVELENGTH"],
            wavelengths * 1e9
        )

        assert list(wavelength_table["BAND"]) == list(BANDS)

        assert (
            hdul["WAVELENGTHS"]
            .columns["WAVELENGTH"].unit == "nm"
        )

        source_powers = hdul["SOURCE_POWERS"].data

        np.testing.assert_allclose(
            source_powers["POWER_A"],
            power_a
        )

        np.testing.assert_allclose(
            source_powers["POWER_B"],
            power_b
        )


# =================================================
# 4. Stellar positions
# =================================================

def test_binary_sources(config):

    hdu = create_source_hdu(config)

    sources = hdu.data

    assert len(sources) == 2

    assert sources["STAR_ID"][0] == config.star_a_id
    assert sources["STAR_ID"][1] == config.star_b_id

    np.testing.assert_allclose(
        sources["X"],
        [0.0, 0.10]
    )

    np.testing.assert_allclose(
        sources["Y"],
        [0.0, 0.0],
        atol=1e-12
    )


def test_single_star_export(
    tmp_path,
    wavelengths
):

    config = SimulationConfig(
        star_a_id="SA94_06",
        star_b_id=None,
        separation_arcsec=0.0,
        image_pixels=16
    )

    filename = save_fits(
        filename=tmp_path / "single.fits",
        data=np.ones((8, 16, 16)),
        config=config,
        wavelengths=wavelengths,
        power_a=np.ones(8),
        power_b=np.zeros(8),
        product_type="ground_truth"
    )

    with fits.open(filename) as hdul:

        header = hdul[0].header

        assert header["NSTARS"] == 1
        assert header["LABEL"] == 0
        assert header["STAR_B"] == "NONE"

        assert "SEP" not in header
        assert "POSANGLE" not in header

        sources = hdul["SOURCES"].data

        assert len(sources) == 1

        assert sources["STAR_ID"][0] == "SA94_06"

        assert np.all(
            hdul["SOURCE_POWERS"].data["POWER_B"] == 0
        )


# =================================================
# 5. Product-specific atmospheric metadata
# =================================================

@pytest.mark.parametrize(
    "product_type, expected_turbulence",
    [
        ("ground_truth", False),
        ("diffraction_limited", False),
        ("long_exposure", True),
        ("speckle", True)
    ]
)
def test_turbulence_metadata(
    config,
    product_type,
    expected_turbulence
):

    header = create_header(
        config,
        product_type=product_type
    )

    assert header["TURB"] == expected_turbulence

    assert ("R0" in header) == expected_turbulence

    assert header["FLUXNORM"] == config.flux_normalization

    assert header["RANDSEED"] == config.random_seed


def test_disabled_turbulence():

    config = SimulationConfig(
        enable_turbulence=False
    )

    for product_type in (
        "ground_truth",
        "diffraction_limited",
        "long_exposure",
        "speckle"
    ):

        header = create_header(
            config,
            product_type=product_type
        )

        assert not header["TURB"]


# =================================================
# 6. Long-exposure metadata
# =================================================

def test_long_exposure_metadata(config):

    header = create_header(
        config,
        product_type="long_exposure"
    )

    assert np.isclose(
        header["EXPTIME"],
        0.015
    )

    assert np.isclose(
        header["TIMESTEP"],
        0.005
    )

    assert header["NSAMPLES"] == 3

    assert np.isclose(
        header["ACTSTEP"],
        0.005
    )

    assert not header["SNAPSHOT"]

    assert "CTYPE4" not in header


# =================================================
# 7. Spatial coordinate metadata
# =================================================

def test_spatial_coordinates(config):

    header = create_header(
        config,
        product_type="ground_truth"
    )

    assert header["CUNIT1"] == "arcsec"
    assert header["CUNIT2"] == "arcsec"

    assert np.isclose(
        header["CDELT1"],
        config.pixel_scale_arcsec
    )

    assert np.isclose(
        header["CDELT2"],
        config.pixel_scale_arcsec
    )

    assert header["CRPIX1"] == 8.5
    assert header["CRPIX2"] == 8.5

    assert header["CRVAL1"] == 0.0
    assert header["CRVAL2"] == 0.0


# =================================================
# 8. Invalid input handling
# =================================================

def test_invalid_shape(
    tmp_path,
    config,
    wavelengths,
    powers
):

    power_a, power_b = powers

    with pytest.raises(ValueError, match="Expected"):

        save_fits(
            filename=tmp_path / "invalid.fits",
            data=np.ones((7, 16, 16)),
            config=config,
            wavelengths=wavelengths,
            power_a=power_a,
            power_b=power_b,
            product_type="long_exposure"
        )


def test_missing_timestamps(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    with pytest.raises(ValueError, match="timestamps"):

        save_fits(
            filename=tmp_path / "invalid.fits",
            data=np.stack([cube, cube]),
            config=config,
            wavelengths=wavelengths,
            power_a=power_a,
            power_b=power_b,
            product_type="speckle"
        )


def test_unexpected_timestamps(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    with pytest.raises(ValueError, match="timestamps"):

        save_fits(
            filename=tmp_path / "invalid.fits",
            data=cube,
            config=config,
            wavelengths=wavelengths,
            times=np.array([0.0]),
            power_a=power_a,
            power_b=power_b,
            product_type="long_exposure"
        )


def test_invalid_cadence(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    with pytest.raises(ValueError, match="cadence"):

        save_fits(
            filename=tmp_path / "invalid.fits",
            data=np.stack([cube, cube]),
            config=config,
            wavelengths=wavelengths,
            times=np.array([0.0, 0.1]),
            power_a=power_a,
            power_b=power_b,
            product_type="speckle"
        )


@pytest.mark.parametrize(
    "invalid_value",
    [-1.0, np.nan, np.inf]
)
def test_invalid_image_values(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube,
    invalid_value
):

    power_a, power_b = powers

    cube[0, 0, 0] = invalid_value

    with pytest.raises(ValueError):

        save_fits(
            filename=tmp_path / "invalid.fits",
            data=cube,
            config=config,
            wavelengths=wavelengths,
            power_a=power_a,
            power_b=power_b,
            product_type="diffraction_limited"
        )


def test_invalid_product_type(config):

    with pytest.raises(ValueError):

        create_header(
            config,
            product_type="unknown"
        )


# =================================================
# 9. File integrity and overwrite protection
# =================================================

def test_checksum(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    filename = save_fits(
        filename=tmp_path / "checksum.fits",
        data=cube,
        config=config,
        wavelengths=wavelengths,
        power_a=power_a,
        power_b=power_b,
        product_type="ground_truth"
    )

    with fits.open(filename, checksum=True) as hdul:

        for hdu in hdul:

            assert hdu.verify_checksum() == 1

            assert hdu.verify_datasum() == 1


def test_overwrite(
    tmp_path,
    config,
    wavelengths,
    powers,
    cube
):

    power_a, power_b = powers

    kwargs = {
        "filename": tmp_path / "overwrite.fits",
        "data": cube,
        "config": config,
        "wavelengths": wavelengths,
        "power_a": power_a,
        "power_b": power_b,
        "product_type": "ground_truth"
    }

    save_fits(**kwargs)

    with pytest.raises(OSError):

        save_fits(**kwargs)

    save_fits(
        **kwargs,
        overwrite=True
    )