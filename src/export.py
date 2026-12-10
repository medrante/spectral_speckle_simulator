
from pathlib import Path

import numpy as np
from astropy.io import fits

from src.config import SimulationConfig, ARCSEC_TO_RAD
from src.photometry import BANDS
from src.sources import get_star_positions


def create_header(config: SimulationConfig):
    """Create metadata for the simulated observation."""

    header = fits.Header()

    # General information
    header["ORIGIN"] = "Multispectral Speckle Simulator"
    header["OBJECT"] = "Simulated Stellar Pair"
    header["SIMULATE"] = True
    header["BUNIT"] = ("relative", "Relative pixel power")

    # Telescope and detector
    header["DIAMETER"] = (
        config.telescope_diameter, "Telescope diameter (m)"
    )
    header["PIXSCALE"] = (
        config.pixel_scale_arcsec, "Arcsec per pixel"
    )
    header["FOV"] = (
        config.field_of_view_arcsec, "Field of view (arcsec)"
    )
    header["PUPILPIX"] = config.pupil_pixels

    # Stellar configuration
    header["STAR_A"] = config.star_a_id
    header["STAR_B"] = config.star_b_id
    header["SEP"] = (
        config.separation_arcsec, "Separation (arcsec)"
    )
    header["POSANGLE"] = (
        config.position_angle_deg, "Angle from +x (deg)"
    )

    # Atmospheric configuration
    header["TURB"] = config.enable_turbulence
    header["SEEING"] = (
        config.seeing_arcsec, "Reference seeing (arcsec)"
    )
    header["R0"] = (
        config.fried_parameter, "Reference Fried parameter (m)"
    )
    header["REFWAVE"] = (
        config.reference_wavelength, "Reference wavelength (m)"
    )
    header["L0"] = (
        config.outer_scale, "Outer scale (m)"
    )
    header["WINDSPD"] = (
        config.wind_speed, "Wind speed (m/s)"
    )

    # Temporal configuration
    header["CADENCE"] = (
        config.exposure_time, "Snapshot interval (s)"
    )
    header["SNAPSHOT"] = (
        True, "Instantaneous frames, not integrated exposures"
    )

    # Spatial coordinate system
    header["CTYPE1"] = "LINEAR"
    header["CTYPE2"] = "LINEAR"

    header["CUNIT1"] = "arcsec"
    header["CUNIT2"] = "arcsec"

    header["CDELT1"] = config.pixel_scale_arcsec
    header["CDELT2"] = config.pixel_scale_arcsec

    header["CRPIX1"] = (config.image_pixels + 1) / 2
    header["CRPIX2"] = (config.image_pixels + 1) / 2

    header["CRVAL1"] = 0.0
    header["CRVAL2"] = 0.0

    # Spectral axis is an index, not a linear wavelength axis
    header["CTYPE3"] = "BAND"
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = 1.0
    header["CDELT3"] = 1.0

    # Time axis
    header["CTYPE4"] = "TIME"
    header["CUNIT4"] = "s"
    header["CRPIX4"] = 1.0
    header["CRVAL4"] = 0.0
    header["CDELT4"] = config.exposure_time

    # Modeling assumptions
    header["HISTORY"] = "Ideal circular telescope aperture."
    header["HISTORY"] = "Monochromatic effective wavelengths."
    header["HISTORY"] = "Star A normalized to unit power per band."
    header["HISTORY"] = "No absolute spectral flux calibration."
    header["HISTORY"] = "Ideal noiseless detector."
    header["HISTORY"] = "Atmospheric extinction not modeled."
    header["HISTORY"] = "Instantaneous atmospheric snapshots."
    header["HISTORY"] = "See WAVELENGTHS extension for spectral coordinates."

    return header


def create_wavelength_hdu(wavelengths):
    """Store the effective wavelength of each spectral band."""

    columns = [
        fits.Column(
            name="BAND",
            format="1A",
            array=np.asarray(BANDS)
        ),
        fits.Column(
            name="WAVELENGTH",
            format="D",
            unit="nm",
            array=np.asarray(wavelengths) * 1e9
        )
    ]

    return fits.BinTableHDU.from_columns(
        columns, name="WAVELENGTHS"
    )


def create_time_hdu(times):
    """Store simulation timestamps."""

    columns = [
        fits.Column(
            name="FRAME",
            format="J",
            array=np.arange(len(times))
        ),
        fits.Column(
            name="TIME",
            format="D",
            unit="s",
            array=np.asarray(times)
        )
    ]

    return fits.BinTableHDU.from_columns(
        columns, name="TIMES"
    )


def create_source_hdu(config):
    """Store ground-truth stellar positions."""

    position_a, position_b = get_star_positions(config)

    positions = np.array(
        [position_a, position_b]
    ) / ARCSEC_TO_RAD

    columns = [
        fits.Column(
            name="STAR_ID",
            format="32A",
            array=[config.star_a_id, config.star_b_id]
        ),
        fits.Column(
            name="X",
            format="D",
            unit="arcsec",
            array=positions[:, 0]
        ),
        fits.Column(
            name="Y",
            format="D",
            unit="arcsec",
            array=positions[:, 1]
        )
    ]

    return fits.BinTableHDU.from_columns(
        columns, name="SOURCES"
    )


def create_source_power_hdu(power_a, power_b):
    """Store the input relative powers in each band."""

    columns = [
        fits.Column(
            name="BAND",
            format="1A",
            array=np.asarray(BANDS)
        ),
        fits.Column(
            name="POWER_A",
            format="D",
            array=np.asarray(power_a)
        ),
        fits.Column(
            name="POWER_B",
            format="D",
            array=np.asarray(power_b)
        )
    ]

    return fits.BinTableHDU.from_columns(
        columns, name="SOURCE_POWERS"
    )


def save_fits(
    filename,
    data,
    config,
    wavelengths,
    times,
    power_a,
    power_b,
    overwrite=False
):
    """Export the temporal multispectral simulation."""

    data = np.asarray(data, dtype=np.float32)
    wavelengths = np.asarray(wavelengths)
    times = np.asarray(times)

    expected_shape = (
        len(times),
        len(wavelengths),
        config.image_pixels,
        config.image_pixels
    )

    if data.shape != expected_shape:
        raise ValueError(
            f"Expected {expected_shape}, got {data.shape}"
        )

    if len(wavelengths) != len(BANDS):
        raise ValueError("Expected eight spectral bands.")

    if len(power_a) != len(BANDS) or len(power_b) != len(BANDS):
        raise ValueError("Source powers must match spectral bands.")

    expected_times = (
        np.arange(len(times)) * config.exposure_time
    )

    if not np.allclose(times, expected_times):
        raise ValueError("Timestamps must match configured cadence.")

    if not np.all(np.isfinite(data)) or np.any(data < 0):
        raise ValueError("Detector data must be finite and nonnegative.")

    header = create_header(config)

    primary = fits.PrimaryHDU(
        data=data,
        header=header
    )

    hdul = fits.HDUList([
        primary,
        create_wavelength_hdu(wavelengths),
        create_time_hdu(times),
        create_source_hdu(config),
        create_source_power_hdu(power_a, power_b)
    ])

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    hdul.writeto(
        filename,
        overwrite=overwrite,
        checksum=True
    )

    hdul.close()

    return filename