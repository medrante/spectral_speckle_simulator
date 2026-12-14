# from time import perf_counter

# import numpy as np

# from src.config import SimulationConfig

# from src.atmosphere import (
#     create_atmosphere,
#     evolve_atmosphere
# )

# from src.propagation import (
#     generate_multispectral_cube
# )

# def get_long_exposure_times(
#     config: SimulationConfig
# ):
#     """Generate midpoint sampling times."""

#     duration = config.long_exposure_time
#     time_step = config.long_exposure_time_step

#     if not np.isfinite(duration) or duration <= 0:
#         raise ValueError(
#             "Long-exposure duration must be positive."
#         )

#     if not np.isfinite(time_step) or time_step <= 0:
#         raise ValueError(
#             "Temporal sampling interval must be positive."
#         )

#     num_samples = config.num_long_exposure_samples

#     dt = duration / num_samples

#     times = (
#         np.arange(num_samples) + 0.5
#     ) * dt

#     return times

# def simulate_long_exposure_cube(
#     config: SimulationConfig,
#     pupil,
#     aperture,
#     focal,
#     propagator,
#     wavelengths,
#     power_a,
#     power_b
# ):
#     """Generate a time-averaged HCIPy intensity cube."""

#     start = perf_counter()

#     # -----------------------------------------
#     # 1. Generate temporal sampling points
#     # -----------------------------------------

#     times = get_long_exposure_times(config)

#     # -----------------------------------------
#     # 2. Handle disabled atmospheric turbulence
#     # -----------------------------------------

#     if not config.enable_turbulence:

#         return generate_multispectral_cube(
#             config,
#             pupil,
#             aperture,
#             focal,
#             wavelengths,
#             power_a,
#             power_b,
#             atmosphere=None,
#             propagator=propagator
#         )

#     # -----------------------------------------
#     # 3. Initialize atmosphere
#     # -----------------------------------------

#     atmosphere = create_atmosphere(
#         config, pupil
#     )

#     # -----------------------------------------
#     # 4. Allocate running accumulator
#     # -----------------------------------------

#     accumulator = np.zeros(
#         (
#             len(wavelengths),
#             config.image_pixels,
#             config.image_pixels
#         ),
#         dtype=np.float64
#     )

#     print("\nGenerating long-exposure observation...")

#     print(
#         "Integration duration:",
#         config.long_exposure_time,
#         "seconds"
#     )

#     print("Temporal samples:", len(times))

#     # -----------------------------------------
#     # 5. Integrate atmospheric realizations
#     # -----------------------------------------

#     for i, time in enumerate(times):

#         evolve_atmosphere(
#             atmosphere, time
#         )

#         intensity_cube = generate_multispectral_cube(
#             config,
#             pupil,
#             aperture,
#             focal,
#             wavelengths,
#             power_a,
#             power_b,
#             atmosphere=atmosphere,
#             propagator=propagator
#         )

#         accumulator += intensity_cube

#         if (
#             (i + 1) % 50 == 0
#             or i + 1 == len(times)
#         ):

#             print(
#                 f"Sample {i+1:04d}/{len(times):04d} | "
#                 f"t = {time:.4f} s"
#             )

#     # -----------------------------------------
#     # 6. Calculate temporal average
#     # -----------------------------------------

#     long_cube = (
#         accumulator / len(times)
#     ).astype(np.float32)

#     elapsed = perf_counter() - start

#     print(
#         f"Long-exposure runtime: {elapsed:.2f} s"
#     )

#     return long_cube

from dataclasses import replace
from time import perf_counter

import numpy as np

from scipy.ndimage import shift

from src.config import SimulationConfig

from src.atmosphere import (
    create_atmosphere,
    evolve_atmosphere
)

from src.optics import create_focal_grid

from src.sources import get_star_positions

from src.propagation import (
    create_propagator,
    generate_multispectral_cube
)


# =================================================
# 1. In-memory PSF cache
# =================================================

_PSF_CACHE = {}


# =================================================
# 2. Temporal sampling
# =================================================

def get_long_exposure_times(
    config: SimulationConfig
):
    """Generate midpoint sampling times."""

    duration = config.long_exposure_time
    time_step = config.long_exposure_time_step

    if not np.isfinite(duration) or duration <= 0:

        raise ValueError(
            "Long-exposure duration must be positive."
        )

    if not np.isfinite(time_step) or time_step <= 0:

        raise ValueError(
            "Temporal sampling interval must be positive."
        )

    num_samples = config.num_long_exposure_samples

    dt = duration / num_samples

    return (
        np.arange(num_samples) + 0.5
    ) * dt


# =================================================
# 3. Generate cache key
# =================================================

def get_psf_cache_key(
    config,
    wavelengths,
    padded_pixels
):
    """Identify a shared optical and atmospheric setup."""

    return (
        config.telescope_diameter,
        config.pupil_pixels,
        padded_pixels,
        config.pixel_scale_arcsec,

        config.enable_turbulence,
        config.seeing_arcsec,
        config.reference_wavelength,
        config.outer_scale,
        config.wind_speed,

        config.long_exposure_time,
        config.long_exposure_time_step,

        config.dataset_seed,

        tuple(wavelengths)
    )


# =================================================
# 4. Generate unit-power long-exposure PSFs
# =================================================

def generate_long_exposure_psfs(
    config,
    pupil,
    aperture,
    wavelengths
):
    """Generate and cache wavelength-dependent PSFs."""

    start = perf_counter()

    # Allow room for off-axis stellar positions.

    padding = int(np.ceil(
        config.max_separation_arcsec
        / config.pixel_scale_arcsec
    )) + 2

    padded_pixels = (
        config.image_pixels + 2 * padding
    )

    cache_key = get_psf_cache_key(
        config,
        wavelengths,
        padded_pixels
    )

    # Reuse an existing PSF cube.

    if cache_key in _PSF_CACHE:

        print("Using cached long-exposure PSFs.")

        return _PSF_CACHE[cache_key], padding

    print("\nGenerating long-exposure PSF cache...")

    # Create a centered, unit-power single star.
    # Use a shared seed rather than a per-system seed.

    psf_config = replace(
        config,

        star_b_id=None,

        separation_arcsec=0.0,
        position_angle_deg=0.0,

        image_pixels=padded_pixels,

        random_seed=config.dataset_seed
    )

    padded_focal = create_focal_grid(
        psf_config
    )

    padded_propagator = create_propagator(
        pupil,
        padded_focal
    )

    times = get_long_exposure_times(
        psf_config
    )

    atmosphere = create_atmosphere(
        psf_config,
        pupil
    )

    num_bands = len(wavelengths)

    unit_power = np.ones(num_bands)

    zero_power = np.zeros(num_bands)

    accumulator = np.zeros(
        (
            num_bands,
            padded_pixels,
            padded_pixels
        ),
        dtype=np.float64
    )

    print("Integration duration:",
          config.long_exposure_time, "seconds")

    print("Atmospheric samples:", len(times))

    print("PSF grid:", padded_pixels, "pixels")

    # Numerically integrate HCIPy intensities.

    for i, time in enumerate(times):

        evolve_atmosphere(
            atmosphere,
            time
        )

        intensity_cube = generate_multispectral_cube(
            psf_config,
            pupil,
            aperture,
            padded_focal,
            wavelengths,
            unit_power,
            zero_power,
            atmosphere=atmosphere,
            propagator=padded_propagator
        )

        accumulator += intensity_cube

        if (
            (i + 1) % 100 == 0
            or i + 1 == len(times)
        ):

            print(
                f"PSF sample {i+1}/{len(times)}"
            )

    psfs = (
        accumulator / len(times)
    ).astype(np.float32)

    # Store the PSFs in memory.

    _PSF_CACHE[cache_key] = psfs

    print(
        f"PSF generation runtime: "
        f"{perf_counter() - start:.2f} s"
    )

    print(
        f"PSF cache size: "
        f"{psfs.nbytes / 1024**2:.2f} MiB"
    )

    return psfs, padding


# =================================================
# 5. Shift a PSF to a stellar position
# =================================================

def shift_psf(
    psf,
    position,
    pixel_scale_rad
):
    """Shift a PSF by a subpixel angular displacement."""

    theta_x, theta_y = position

    shift_x = theta_x / pixel_scale_rad

    shift_y = theta_y / pixel_scale_rad

    # NumPy image axes are ordered (y, x).

    shifted_psf = shift(
        psf,
        shift=(shift_y, shift_x),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False
    )

    return shifted_psf


# =================================================
# 6. Generate long-exposure stellar observation
# =================================================

def simulate_long_exposure_cube(
    config: SimulationConfig,
    pupil,
    aperture,
    focal,
    propagator,
    wavelengths,
    power_a,
    power_b
):
    """Generate a long-exposure cube using cached PSFs."""

    start = perf_counter()

    # Preserve the original temporal validation.

    get_long_exposure_times(config)

    # Without turbulence, retain direct propagation.

    if not config.enable_turbulence:

        return generate_multispectral_cube(
            config,
            pupil,
            aperture,
            focal,
            wavelengths,
            power_a,
            power_b,
            atmosphere=None,
            propagator=propagator
        )

    # Retrieve or generate the atmospheric PSFs.

    psfs, padding = generate_long_exposure_psfs(
        config,
        pupil,
        aperture,
        wavelengths
    )

    # Retrieve exact stellar positions.

    position_a, position_b = get_star_positions(
        config
    )

    # Prevent shifts beyond the available padding.

    for position in (position_a, position_b):

        if position is not None:

            displacement = (
                np.max(np.abs(position))
                / config.pixel_scale_rad
            )

            if displacement > padding - 1:

                raise ValueError(
                    "Stellar position exceeds PSF padding."
                )

    # Allocate final detector-sized intensity cube.

    long_cube = np.zeros(
        (
            len(wavelengths),
            config.image_pixels,
            config.image_pixels
        ),
        dtype=np.float32
    )

    # Crop indices for the original detector.

    lower = padding

    upper = padding + config.image_pixels

    # Construct each spectral image.

    for i in range(len(wavelengths)):

        psf = psfs[i]

        # Primary star.

        image_a = power_a[i] * shift_psf(
            psf,
            position_a,
            config.pixel_scale_rad
        )

        combined_image = image_a

        # Secondary star, if present.

        if position_b is not None:

            image_b = power_b[i] * shift_psf(
                psf,
                position_b,
                config.pixel_scale_rad
            )

            combined_image = image_a + image_b

        # Crop to the original detector dimensions.

        long_cube[i] = combined_image[
            lower:upper,
            lower:upper
        ]

    print(
        f"Long-exposure runtime: "
        f"{perf_counter() - start:.2f} s"
    )

    return long_cube
