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
    summarize_captured_power,
    validate_captured_power
)

from src.long_exposure import (
    simulate_long_exposure_cube
)

from src.ground_truth import (
    generate_ground_truth_cube
)

from src.visualization import (
    generate_simulation_figures
)

from src.export import save_fits


# 1. Prepare stellar photometry
def prepare_stellar_sources(
    config: SimulationConfig,
    catalog=None,
    wavelengths=None
):
    """Prepare photometry for a single- or binary-star system."""

    if catalog is None:
        catalog = load_catalog()

    if wavelengths is None:
        wavelengths = load_bands()

    star_a = get_star(
        catalog,
        config.star_a_id
    )

    star_b = None

    if config.star_b_id is not None:

        star_b = get_star(
            catalog,
            config.star_b_id
        )

    power_a, power_b = get_source_powers(
        star_a,
        star_b,
        normalization=config.flux_normalization
    )

    return wavelengths, power_a, power_b


# 2. Generate temporal speckle observations
def generate_speckle_sequence(
    config: SimulationConfig,
    pupil,
    aperture,
    focal,
    propagator,
    wavelengths,
    power_a,
    power_b
):
    """Generate instantaneous multispectral snapshots."""

    if config.num_exposures < 1:

        raise ValueError(
            "At least one exposure is required."
        )

    if (
        not np.isfinite(config.exposure_time)
        or config.exposure_time <= 0
    ):

        raise ValueError(
            "Exposure time must be positive and finite."
        )

    atmosphere = None

    if config.enable_turbulence:

        atmosphere = create_atmosphere(
            config,
            pupil
        )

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

    for i, time in enumerate(times):

        frame_start = perf_counter()

        if atmosphere is not None:

            evolve_atmosphere(
                atmosphere,
                time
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
            intensity_cube,
            focal
        )

        elapsed = perf_counter() - frame_start

        print(
            f"Frame {i+1:02d}/{len(times):02d} | "
            f"t = {time*1000:6.1f} ms | "
            f"Runtime = {elapsed:.2f} s"
        )

    return data, times


# 3. Validate numerical output
def validate_cube(cube, name):
    """Validate numerical values in an imaging product."""

    if not np.all(np.isfinite(cube)):

        raise RuntimeError(
            f"{name} contains nonfinite values."
        )

    if np.any(cube < 0):

        raise RuntimeError(
            f"{name} contains negative values."
        )

    if not np.any(cube > 0):

        raise RuntimeError(
            f"{name} contains no detected signal."
        )


# Export simulation products
def export_products(
    products,
    config,
    wavelengths,
    power_a,
    power_b,
    times,
    output_dir,
    overwrite=False
):
    """Save all requested imaging products as FITS files."""

    output_dir = Path(output_dir)

    filenames = {
        "ground_truth": "ground_truth.fits",
        "diffraction_limited": "diffraction_limited.fits",
        "long_exposure": "long_exposure.fits",
        "speckle": "speckle.fits"
    }

    paths = {}

    # Check for existing files before writing anything.

    if not overwrite:

        for name in products:

            filename = output_dir / filenames[name]

            if filename.exists():

                raise FileExistsError(
                    f"Output already exists: {filename}"
                )

    print("\nExporting FITS products...")

    for name, cube in products.items():

        filename = output_dir / filenames[name]

        product_times = (
            times if name == "speckle" else None
        )

        saved_path = save_fits(
            filename=filename,
            data=cube,
            config=config,
            wavelengths=wavelengths,
            times=product_times,
            power_a=power_a,
            power_b=power_b,
            overwrite=overwrite,
            product_type=name
        )

        paths[name] = saved_path

        print(f"Saved: {saved_path}")

    return paths

# Analyze the power
def analyze_captured_power(
    products,
    wavelengths,
    power_a,
    power_b
):
    """Analyze captured power for all imaging products."""

    expected_power = power_a + power_b

    diagnostics = {}

    print("\nCAPTURED POWER ANALYSIS")
    print("=" * 70)

    for name, cube in products.items():

        summary = summarize_captured_power(
            cube,
            expected_power
        )

        validate_captured_power(
            summary["fraction"],
            product_type=name
        )

        diagnostics[name] = summary

        print(f"\n{name.upper()}")

        print(
            f"{'Band':<5} "
            f"{'nm':>7} "
            f"{'Input':>10} "
            f"{'Captured':>10} "
            f"{'Fraction':>10} "
            f"{'Std (pp, percentage points)':>10}"
        )

        print("-" * 70)

        for i, wavelength in enumerate(wavelengths):

            mean_fraction = (
                summary["mean_fraction"][i]
            )

            mean_captured = (
                mean_fraction * expected_power[i]
            )

            std_fraction = (
                summary["std_fraction"][i]
            )

            std_display = (
                f"{std_fraction * 100:.2f}"
                if name == "speckle"
                else "--"
            )

            print(
                f"{BANDS[i]:<5} "
                f"{wavelength * 1e9:7.1f} "
                f"{expected_power[i]:10.4f} "
                f"{mean_captured:10.4f} "
                f"{mean_fraction * 100:9.2f}% "
                f"{std_display:>10}"
            )

    return diagnostics


# Main simulation pipeline
def run_simulation(
    config: SimulationConfig,
    output_dir="output",
    catalog=None,
    wavelengths=None,
    *,
    export_fits=True,
    overwrite=False
):
    """Simulate a single- or binary-star system.

    Supported imaging products:

        - Ground-truth multispectral cube
        - Diffraction-limited multispectral cube
        - HCIPy long-exposure multispectral cube
        - Temporal multispectral speckle sequence

    Returns imaging products, spectral coordinates,
    stellar powers, timestamps, and exported file paths.
    """

    start = perf_counter()

    output_dir = Path(output_dir)

    # Validate simulation configuration

    if config.enable_noise or config.enable_extinction:

        raise NotImplementedError(
            "Noise and extinction are not implemented yet."
        )

    if not any((
        config.save_ground_truth,
        config.save_diffraction_limited,
        config.save_long_exposure,
        config.save_speckle
    )):

        raise ValueError(
            "At least one imaging product must be enabled."
        )

    # Prepare stellar photometry
    wavelengths, power_a, power_b = (
        prepare_stellar_sources(
            config,
            catalog,
            wavelengths
        )
    )

    print("\nMULTISPECTRAL SIMULATOR")
    print("=" * 50)

    print("\nStellar configuration")

    print("Star A:", config.star_a_id)
    print("Star B:", config.star_b_id)

    print(
        "System type:",
        "Binary" if config.star_b_id is not None
        else "Single"
    )

    if config.star_b_id is not None:

        print(
            "Separation:",
            config.separation_arcsec,
            "arcsec"
        )

        print(
            "Separation in lambda/D:",
            config.separation_lod
        )

        print(
            "Position angle:",
            config.position_angle_deg,
            "degrees"
        )

    print("Spectral bands:", len(wavelengths))

    print(
        "Flux normalization:",
        config.flux_normalization
    )

    # Build optical system

    pupil, aperture, focal = (
        build_optical_system(config)
    )

    # Ground truth does not require a propagator.

    needs_propagation = any((
        config.save_diffraction_limited,
        config.save_long_exposure,
        config.save_speckle
    ))

    propagator = None

    if needs_propagation:

        propagator = create_propagator(
            pupil,
            focal
        )

    print("\nOptical configuration")

    print(
        "Diameter:",
        config.telescope_diameter,
        "m"
    )

    print(
        "Pixel scale:",
        config.pixel_scale_arcsec,
        "arcsec"
    )

    print(
        "Field of view:",
        config.field_of_view_arcsec,
        "arcsec"
    )

    print(
        "Reference diffraction scale:",
        config.diffraction_scale_arcsec,
        "arcsec"
    )

    # Atmospheric configuration
    print("\nAtmospheric configuration")

    print(
        "Turbulence enabled:",
        config.enable_turbulence
    )

    if config.enable_turbulence:

        print(
            "Seeing:",
            config.seeing_arcsec,
            "arcsec"
        )

        print(
            "Fried parameter:",
            config.fried_parameter,
            "m"
        )

        print(
            "Outer scale:",
            config.outer_scale,
            "m"
        )

        print(
            "Wind speed:",
            config.wind_speed,
            "m/s"
        )

    products = {}

    times = None

    # Generate ground-truth cube
    if config.save_ground_truth:

        print("\nGenerating ground-truth cube...")

        ground_truth = generate_ground_truth_cube(
            config,
            focal,
            wavelengths,
            power_a,
            power_b
        )

        products["ground_truth"] = ground_truth

    # Generate diffraction-limited cube
    if config.save_diffraction_limited:

        print(
            "\nGenerating diffraction-limited baseline..."
        )

        clean_intensity = generate_multispectral_cube(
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

        clean_cube = detect(
            clean_intensity,
            focal
        )

        products["diffraction_limited"] = clean_cube

    # Generate long-exposure cube
    if config.save_long_exposure:

        print("\nGenerating long-exposure cube...")

        long_intensity = simulate_long_exposure_cube(
            config,
            pupil,
            aperture,
            focal,
            propagator,
            wavelengths,
            power_a,
            power_b
        )

        long_cube = detect(
            long_intensity,
            focal
        )

        products["long_exposure"] = long_cube

    # Generate optional speckle sequence
    if config.save_speckle:

        print(
            "\nGenerating temporal speckle observations..."
        )

        data, times = generate_speckle_sequence(
            config,
            pupil,
            aperture,
            focal,
            propagator,
            wavelengths,
            power_a,
            power_b
        )

        products["speckle"] = data

    # 5.9 Validate imaging products
    print("\nValidating imaging products...")

    for name, cube in products.items():

        validate_cube(cube, name)

        expected_shape = (
            len(wavelengths),
            config.image_pixels,
            config.image_pixels
        )

        if name == "speckle":

            expected_shape = (
                config.num_exposures,
                *expected_shape
            )

        if cube.shape != expected_shape:

            raise RuntimeError(
                f"{name} has shape {cube.shape}; "
                f"expected {expected_shape}."
            )

        print(f"{name}: PASSED")
    
    # analyze the power
    power_diagnostics = analyze_captured_power(
        products,
        wavelengths,
        power_a,
        power_b
    )

    # Export FITS products
    paths = {}

    if export_fits:

        paths = export_products(
            products,
            config,
            wavelengths,
            power_a,
            power_b,
            times,
            output_dir,
            overwrite=overwrite
        )

    # Generate optional visualization figures
    figure_paths = {}

    if config.save_figures:

        figure_paths = generate_simulation_figures(
            products=products,
            wavelengths=wavelengths,
            power_a=power_a,
            power_b=power_b,
            times=times,
            diagnostics=power_diagnostics,
            config=config,
            output_dir=output_dir / "figures",
            overwrite=overwrite
        )

    # Print simulation summary

    elapsed = perf_counter() - start

    total_memory = sum(
        cube.nbytes
        for cube in products.values()
    )

    print("\nSIMULATION COMPLETE")
    print("=" * 50)

    for name, cube in products.items():

        print(
            f"{name}: "
            f"{cube.shape} | "
            f"{cube.dtype} | "
            f"{cube.nbytes / 1024**2:.2f} MiB"
        )

    print(
        f"\nTotal product memory: "
        f"{total_memory / 1024**2:.2f} MiB"
    )

    print("FITS files saved:", len(paths))
    print("Figures saved:", len(figure_paths))

    if paths:

        print("Output directory:", output_dir)

    print(
        f"Total runtime: {elapsed:.2f} seconds"
    )

    # Return simulation results

    return {
        "products": products,
        "wavelengths": wavelengths,
        "power_a": power_a,
        "power_b": power_b,
        "times": times,
        "paths": paths,
        "power_diagnostics": power_diagnostics,
        "figure_paths": figure_paths
    }