from pathlib import Path
from time import perf_counter

import numpy as np

from src.config import SimulationConfig

from src.photometry import (
    BANDS,
    load_bands,
    load_catalog,
    get_star,
    get_source_powers
)

from src.optics import build_optical_system

from src.atmosphere import (
    create_atmosphere,
    evolve_atmosphere
)

from src.propagation import (
    create_propagator,
    generate_multispectral_cube
)

from src.detector import (
    detect,
    get_total_detected_power
)

from src.export import save_fits

from src.visualization import (
    plot_stellar_contrast,
    plot_multispectral_comparison,
    plot_temporal_sequence,
    plot_temporal_average
)


def run_simulation(config, output_dir="output"):
    """Run the complete multispectral speckle simulation."""

    start = perf_counter()

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if config.num_exposures < 1:
        raise ValueError("At least one exposure is required.")

    if config.enable_noise or config.enable_extinction:
        raise NotImplementedError(
            "Noise and extinction are not implemented yet."
        )

    print("\nMULTISPECTRAL SPECKLE SIMULATOR")
    print("=" * 50)

    # -----------------------------------------
    # 1. Load stellar photometry
    # -----------------------------------------

    wavelengths = load_bands()

    catalog = load_catalog()

    star_a = get_star(
        catalog, config.star_a_id
    )

    star_b = get_star(
        catalog, config.star_b_id
    )

    power_a, power_b = get_source_powers(
        star_a, star_b
    )

    print("\nStellar configuration")

    print("Star A:", config.star_a_id)
    print("Star B:", config.star_b_id)
    print("Separation:", config.separation_arcsec, "arcsec")
    print("Spectral bands:", len(wavelengths))

    # -----------------------------------------
    # 2. Build optical system
    # -----------------------------------------

    pupil, aperture, focal = (
        build_optical_system(config)
    )

    propagator = create_propagator(
        pupil, focal
    )

    print("\nOptical configuration")

    print("Diameter:", config.telescope_diameter, "m")
    print("Pixel scale:", config.pixel_scale_arcsec, "arcsec")
    print("Field of view:", config.field_of_view_arcsec, "arcsec")

    # -----------------------------------------
    # 3. Generate diffraction-limited baseline
    # -----------------------------------------

    print("\nGenerating diffraction-limited baseline...")

    clean_intensity = generate_multispectral_cube(
        config,
        pupil,
        aperture,
        focal,
        wavelengths,
        power_a,
        power_b,
        propagator=propagator
    )

    clean_cube = detect(
        clean_intensity, focal
    )

    # -----------------------------------------
    # 4. Initialize atmosphere
    # -----------------------------------------

    atmosphere = create_atmosphere(
        config, pupil
    )

    print("\nAtmospheric configuration")

    print("Turbulence enabled:", config.enable_turbulence)
    print("Seeing:", config.seeing_arcsec, "arcsec")
    print("Fried parameter:", config.fried_parameter, "m")

    # -----------------------------------------
    # 5. Allocate temporal dataset
    # -----------------------------------------

    times = (
        np.arange(config.num_exposures)
        * config.exposure_time
    )

    data = np.zeros(
        (
            config.num_exposures,
            len(wavelengths),
            config.image_pixels,
            config.image_pixels
        ),
        dtype=np.float32
    )

    # -----------------------------------------
    # 6. Generate multispectral speckle frames
    # -----------------------------------------

    print("\nGenerating temporal observations...")

    for i, time in enumerate(times):

        frame_start = perf_counter()

        evolve_atmosphere(
            atmosphere, time
        )

        intensity_cube = generate_multispectral_cube(
            config,
            pupil,
            aperture,
            focal,
            wavelengths,
            power_a,
            power_b,
            atmosphere=atmosphere,
            propagator=propagator
        )

        data[i] = detect(
            intensity_cube, focal
        )

        elapsed = perf_counter() - frame_start

        print(
            f"Frame {i+1:02d}/{len(times):02d} | "
            f"t = {time*1000:6.1f} ms | "
            f"Runtime = {elapsed:.2f} s"
        )

    # -----------------------------------------
    # 7. Validate numerical output
    # -----------------------------------------

    if not np.all(np.isfinite(data)):
        raise RuntimeError("Nonfinite simulation values.")

    if np.any(data < 0):
        raise RuntimeError("Negative detector measurements.")

    detected_power = get_total_detected_power(
        data
    )

    mean_power = detected_power.mean(axis=0)

    expected_power = power_a + power_b

    captured_fraction = (
        mean_power / expected_power
    )

    print("\nPower validation")

    print("Band | Expected | Detected | Captured")

    for i, band in enumerate(BANDS):

        print(
            f"{band:4s} | "
            f"{expected_power[i]:8.4f} | "
            f"{mean_power[i]:8.4f} | "
            f"{captured_fraction[i]*100:7.2f}%"
        )

    # -----------------------------------------
    # 8. Export FITS dataset
    # -----------------------------------------

    fits_path = save_fits(
        filename=output_dir / "multispectral_speckle.fits",
        data=data,
        config=config,
        wavelengths=wavelengths,
        times=times,
        power_a=power_a,
        power_b=power_b,
        overwrite=True
    )

    # -----------------------------------------
    # 9. Generate scientific figures
    # -----------------------------------------

    print("\nGenerating figures...")

    plot_stellar_contrast(
        wavelengths,
        power_a,
        power_b,
        output_dir / "stellar_contrast.png"
    )

    plot_multispectral_comparison(
        clean_cube,
        data[0],
        wavelengths,
        config,
        output_dir / "multispectral_comparison.png"
    )

    plot_temporal_sequence(
        data,
        wavelengths,
        times,
        config,
        output_dir / "temporal_sequence.png"
    )

    plot_temporal_average(
        data,
        wavelengths,
        config,
        output_dir / "temporal_average.png"
    )

    # -----------------------------------------
    # 10. Print simulation summary
    # -----------------------------------------

    elapsed = perf_counter() - start

    print("\nSIMULATION COMPLETE")
    print("=" * 50)

    print("Dataset shape:", data.shape)
    print("Data type:", data.dtype)
    print("Memory:", data.nbytes / 1024**2, "MiB")
    print("FITS file:", fits_path)
    print("Total runtime:", round(elapsed, 2), "seconds")

    return data


def main():

    config = SimulationConfig()

    run_simulation(config)


if __name__ == "__main__":

    main()