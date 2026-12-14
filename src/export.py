from pathlib import Path

import numpy as np
from astropy.io import fits

from src.config import SimulationConfig, ARCSEC_TO_RAD
from src.photometry import BANDS
from src.sources import get_star_positions


PRODUCT_TYPES = (
    "ground_truth",
    "diffraction_limited",
    "long_exposure",
    "speckle"
)


# =================================================
# 1. Primary FITS header
# =================================================

def create_header(
    config: SimulationConfig,
    product_type="speckle"
):
    """Create product-specific observation metadata."""

    if product_type not in PRODUCT_TYPES:
        raise ValueError(
            f"Unknown imaging product: {product_type}"
        )

    header = fits.Header()

    is_binary = config.star_b_id is not None

    turbulence_applied = (
        config.enable_turbulence
        and product_type in ("long_exposure", "speckle")
    )

    # General information.

    header["ORIGIN"] = "Multispectral Speckle Simulator"

    header["OBJECT"] = (
        "Simulated Stellar Pair"
        if is_binary
        else "Simulated Single Star"
    )

    header["SIMULATE"] = True
    header["PRODTYPE"] = product_type
    header["BUNIT"] = ("relative", "Relative pixel power")

    header["FLUXNORM"] = config.flux_normalization

    # Telescope and detector configuration.

    header["DIAMETER"] = (
        config.telescope_diameter,
        "Telescope diameter (m)"
    )

    header["PIXSCALE"] = (
        config.pixel_scale_arcsec,
        "Arcsec per pixel"
    )

    header["FOV"] = (
        config.field_of_view_arcsec,
        "Field of view (arcsec)"
    )

    header["PUPILPIX"] = config.pupil_pixels

    header["DIFFLIM"] = (
        config.diffraction_scale_arcsec,
        "Reference lambda/D (arcsec)"
    )

    # Stellar configuration.

    header["NSTARS"] = 2 if is_binary else 1
    header["LABEL"] = int(is_binary)

    header["STAR_A"] = config.star_a_id

    header["STAR_B"] = (
        config.star_b_id
        if is_binary
        else "NONE"
    )

    if is_binary:

        header["SEP"] = (
            config.separation_arcsec,
            "Separation (arcsec)"
        )

        header["SEPLOD"] = (
            config.separation_lod,
            "Separation in reference lambda/D"
        )

        header["POSANGLE"] = (
            config.position_angle_deg,
            "Angle CCW from +x (deg)"
        )

    # Atmospheric configuration.

    header["TURB"] = (
        turbulence_applied,
        "Atmospheric turbulence applied"
    )

    header["REFWAVE"] = (
        config.reference_wavelength,
        "Reference wavelength (m)"
    )

    if turbulence_applied:

        header["SEEING"] = (
            config.seeing_arcsec,
            "Configured reference seeing (arcsec)"
        )

        header["R0"] = (
            config.fried_parameter,
            "Reference Fried parameter (m)"
        )

        header["L0"] = (
            config.outer_scale,
            "Outer scale (m)"
        )

        header["WINDSPD"] = (
            config.wind_speed,
            "Wind speed (m/s)"
        )

    header["RANDSEED"] = (
        int(config.random_seed),
        "Configured simulation seed"
    )

    # Temporal configuration.

    header["SNAPSHOT"] = (
        product_type == "speckle",
        "Instantaneous atmospheric samples"
    )

    if product_type == "speckle":

        header["CADENCE"] = (
            config.exposure_time,
            "Snapshot interval (s)"
        )

    elif product_type == "long_exposure":

        header["EXPTIME"] = (
            config.long_exposure_time,
            "Requested integration duration (s)"
        )

        header["TIMESTEP"] = (
            config.long_exposure_time_step,
            "Requested integration step (s)"
        )

        if turbulence_applied:

            from src.long_exposure import (
                get_long_exposure_times
            )

            sample_times = get_long_exposure_times(config)

            header["NSAMPLES"] = len(sample_times)

            header["ACTSTEP"] = (
                config.long_exposure_time
                / len(sample_times),
                "Actual integration interval (s)"
            )

        else:

            header["NSAMPLES"] = (
                1,
                "Single static optical evaluation"
            )

    # Spatial coordinate system.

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

    # Spectral axis.
    # This is a band index, not a linear wavelength axis.

    header["CTYPE3"] = "BAND"
    header["CRPIX3"] = 1.0
    header["CRVAL3"] = 1.0
    header["CDELT3"] = 1.0

    # Time axis exists only for speckle sequences.

    if product_type == "speckle":

        header["CTYPE4"] = "TIME"
        header["CUNIT4"] = "s"

        header["CRPIX4"] = 1.0
        header["CRVAL4"] = 0.0

        header["CDELT4"] = config.exposure_time

    # Modeling assumptions.

    header["HISTORY"] = "Monochromatic effective wavelengths."

    header["HISTORY"] = (
        "Relative ECAS photometry; no absolute flux calibration."
    )

    header["HISTORY"] = (
        f"Flux normalization: {config.flux_normalization}"
    )

    header["HISTORY"] = (
        "See WAVELENGTHS extension for spectral coordinates."
    )

    if product_type == "ground_truth":

        header["HISTORY"] = (
            "Ideal point sources with bilinear subpixel deposition."
        )

        header["HISTORY"] = (
            "No optical propagation or detector conversion."
        )

    else:

        header["HISTORY"] = "Ideal circular telescope aperture."
        header["HISTORY"] = "Ideal noiseless detector."
        header["HISTORY"] = "Atmospheric extinction not modeled."

    if product_type == "long_exposure":

        if turbulence_applied:

            header["HISTORY"] = (
                "Temporal average of HCIPy intensity samples."
            )

        else:

            header["HISTORY"] = (
                "Static diffraction-limited observation."
            )

    elif product_type == "speckle":

        header["HISTORY"] = (
            "Instantaneous snapshots, not integrated exposures."
        )

    return header


# =================================================
# 2. Wavelength extension
# =================================================

def create_wavelength_hdu(wavelengths):
    """Store effective wavelengths for all spectral bands."""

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
        columns,
        name="WAVELENGTHS"
    )


# =================================================
# 3. Temporal extension
# =================================================

def create_time_hdu(times):
    """Store instantaneous observation timestamps."""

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
        columns,
        name="TIMES"
    )


# =================================================
# 4. Stellar position extension
# =================================================

def create_source_hdu(config):
    """Store exact ground-truth stellar positions."""

    position_a, position_b = get_star_positions(config)

    star_ids = [config.star_a_id]
    positions = [position_a]

    if position_b is not None:

        star_ids.append(config.star_b_id)
        positions.append(position_b)

    positions = (
        np.asarray(positions, dtype=float)
        / ARCSEC_TO_RAD
    )

    columns = [
        fits.Column(
            name="STAR_ID",
            format="32A",
            array=star_ids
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
        columns,
        name="SOURCES"
    )


# =================================================
# 5. Stellar power extension
# =================================================

def create_source_power_hdu(power_a, power_b):
    """Store input relative stellar powers in each band."""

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
        columns,
        name="SOURCE_POWERS"
    )


# =================================================
# 6. Validate export inputs
# =================================================

def validate_export_data(
    data,
    config,
    wavelengths,
    times,
    power_a,
    power_b,
    product_type
):
    """Validate image dimensions and scientific metadata."""

    if product_type not in PRODUCT_TYPES:
        raise ValueError(
            f"Unknown imaging product: {product_type}"
        )

    if wavelengths.shape != (len(BANDS),):
        raise ValueError("Expected eight spectral bands.")

    if (
        not np.all(np.isfinite(wavelengths))
        or np.any(wavelengths <= 0)
        or np.any(np.diff(wavelengths) <= 0)
    ):
        raise ValueError("Invalid wavelengths.")

    if (
        power_a.shape != wavelengths.shape
        or power_b.shape != wavelengths.shape
    ):
        raise ValueError(
            "Source powers must match spectral bands."
        )

    if (
        not np.all(np.isfinite(power_a))
        or np.any(power_a <= 0)
    ):
        raise ValueError("Invalid primary source powers.")

    if not np.all(np.isfinite(power_b)):
        raise ValueError("Invalid secondary source powers.")

    if config.star_b_id is None:

        if np.any(power_b != 0):
            raise ValueError(
                "Single-star systems require zero secondary power."
            )

    elif np.any(power_b <= 0):

        raise ValueError(
            "Binary systems require positive secondary powers."
        )

    spatial_shape = (
        config.image_pixels,
        config.image_pixels
    )

    if product_type == "speckle":

        if times is None:
            raise ValueError(
                "Speckle data requires timestamps."
            )

        if (
            times.ndim != 1
            or times.size == 0
            or not np.all(np.isfinite(times))
        ):
            raise ValueError("Invalid timestamps.")

        if config.exposure_time <= 0:
            raise ValueError("Invalid snapshot interval.")

        expected_shape = (
            len(times),
            len(wavelengths),
            *spatial_shape
        )

        expected_times = (
            np.arange(len(times))
            * config.exposure_time
        )

        if not np.allclose(
            times,
            expected_times,
            rtol=1e-9,
            atol=1e-12
        ):
            raise ValueError(
                "Timestamps must match configured cadence."
            )

    else:

        if times is not None:
            raise ValueError(
                "Three-dimensional cubes must not have timestamps."
            )

        expected_shape = (
            len(wavelengths),
            *spatial_shape
        )

    if data.shape != expected_shape:
        raise ValueError(
            f"Expected {expected_shape}, got {data.shape}"
        )

    if (
        not np.all(np.isfinite(data))
        or np.any(data < 0)
    ):
        raise ValueError(
            "Image data must be finite and nonnegative."
        )


# =================================================
# 7. Save FITS file
# =================================================

def save_fits(
    filename,
    data,
    config,
    wavelengths,
    times=None,
    power_a=None,
    power_b=None,
    overwrite=False,
    product_type="speckle"
):
    """Export a multispectral imaging product.

    Three-dimensional products:
        (bands, y, x)

    Four-dimensional speckle products:
        (time, bands, y, x)
    """

    if power_a is None or power_b is None:
        raise ValueError("Source powers are required.")

    data = np.asarray(data, dtype=np.float32)

    wavelengths = np.asarray(
        wavelengths,
        dtype=float
    )

    power_a = np.asarray(power_a, dtype=float)
    power_b = np.asarray(power_b, dtype=float)

    if times is not None:
        times = np.asarray(times, dtype=float)

    validate_export_data(
        data,
        config,
        wavelengths,
        times,
        power_a,
        power_b,
        product_type
    )

    header = create_header(
        config,
        product_type=product_type
    )

    primary = fits.PrimaryHDU(
        data=data,
        header=header
    )

    extensions = [
        primary,
        create_wavelength_hdu(wavelengths)
    ]

    if product_type == "speckle":

        extensions.append(
            create_time_hdu(times)
        )

    extensions.extend([
        create_source_hdu(config),
        create_source_power_hdu(power_a, power_b)
    ])

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with fits.HDUList(extensions) as hdul:

        hdul.writeto(
            filename,
            overwrite=overwrite,
            checksum=True
        )

    return filename