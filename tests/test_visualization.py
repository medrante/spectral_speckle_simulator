from dataclasses import replace

import pytest
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.detector import summarize_captured_power

from src.config import SimulationConfig

from src.photometry import load_bands

from src.visualization import (
    get_extent,
    display_stretch,
    plot_stellar_contrast,
    plot_multispectral_comparison,
    plot_temporal_sequence,
    plot_temporal_average,
    plot_imaging_products,
    plot_stellar_spectra,
    plot_captured_power,
    generate_simulation_figures
)




def test_extent():

    config = SimulationConfig()

    np.testing.assert_allclose(
        get_extent(config),
        [-0.768, 0.768, -0.768, 0.768]
    )

def test_custom_extent():

    config = SimulationConfig(
        image_pixels=64,
        pixel_scale_arcsec=0.02
    )

    np.testing.assert_allclose(
        get_extent(config),
        [-0.64, 0.64, -0.64, 0.64]
    )

def test_display_stretch():

    image = np.array([0.0, 0.25, 1.0])

    result = display_stretch(image, 1.0)

    np.testing.assert_allclose(
        result,
        [0.0, 0.5, 1.0]
    )


def test_zero_image():

    image = np.zeros((16, 16))

    result = display_stretch(image, 0.0)

    assert np.all(np.isfinite(result))
    assert np.all(result == 0)


def test_plot_generation(tmp_path):

    config = SimulationConfig(
        image_pixels=16,
        num_exposures=2
    )

    wavelengths = load_bands()

    times = np.array([0.0, 0.005])

    data = np.ones((2, 8, 16, 16))

    paths = [
        plot_stellar_contrast(
            wavelengths,
            np.ones(8),
            np.full(8, 0.5),
            tmp_path / "contrast.png"
        ),

        plot_multispectral_comparison(
            data[0],
            data[1],
            wavelengths,
            config,
            tmp_path / "comparison.png"
        ),

        plot_temporal_sequence(
            data,
            wavelengths,
            times,
            config,
            tmp_path / "sequence.png"
        ),

        plot_temporal_average(
            data,
            wavelengths,
            config,
            tmp_path / "average.png"
        )
    ]

    for path in paths:

        assert path.exists()
        assert path.stat().st_size > 0


# =================================================
# Shared visualization test data
# =================================================

@pytest.fixture
def visualization_data():

    config = SimulationConfig(
        image_pixels=16,
        num_exposures=2,

        star_a_id="SA94_06",
        star_b_id="SA94_07"
    )

    wavelengths = load_bands()

    power_a = np.ones(8)

    power_b = np.full(8, 0.5)

    expected_power = power_a + power_b

    cube = np.ones(
        (8, 16, 16),
        dtype=np.float32
    )

    cube *= (
        expected_power[:, None, None]
        / 16**2
    )

    products = {
        "ground_truth": cube.copy(),
        "diffraction_limited": cube * 0.95,
        "long_exposure": cube * 0.70,
        "speckle": np.stack([
            cube * 0.65,
            cube * 0.75
        ])
    }

    diagnostics = {
        name: summarize_captured_power(
            data,
            expected_power
        )
        for name, data in products.items()
    }

    return {
        "config": config,
        "wavelengths": wavelengths,
        "power_a": power_a,
        "power_b": power_b,
        "products": products,
        "diagnostics": diagnostics,
        "times": np.array([0.0, 0.005])
    }


# Unified comparison
def test_imaging_products(
    visualization_data,
    tmp_path
):

    data = visualization_data

    path = plot_imaging_products(
        data["products"],
        data["wavelengths"],
        data["config"],
        tmp_path / "comparison.png"
    )

    assert path.exists()

    assert path.stat().st_size > 0


# Single imaging product
def test_single_imaging_product(
    visualization_data,
    tmp_path
):

    data = visualization_data

    products = {
        "ground_truth":
            data["products"]["ground_truth"]
    }

    path = plot_imaging_products(
        products,
        data["wavelengths"],
        data["config"],
        tmp_path / "ground_truth.png"
    )

    assert path.exists()


# Spectral power figure
@pytest.mark.parametrize(
    "is_binary",
    [True, False]
)
def test_stellar_spectra(
    visualization_data,
    tmp_path,
    is_binary
):

    data = visualization_data

    config = replace(
        data["config"],
        star_b_id=(
            "SA94_07" if is_binary else None
        )
    )

    power_b = (
        data["power_b"]
        if is_binary
        else np.zeros(8)
    )

    path = plot_stellar_spectra(
        data["wavelengths"],
        data["power_a"],
        power_b,
        config,
        tmp_path / "spectra.png"
    )

    assert path.exists()

    assert path.stat().st_size > 0


# Captured-power figure
def test_captured_power_plot(
    visualization_data,
    tmp_path
):

    data = visualization_data

    path = plot_captured_power(
        data["diagnostics"],
        data["wavelengths"],
        tmp_path / "power.png"
    )

    assert path.exists()

    assert path.stat().st_size > 0


# Generate all available figures
def test_generate_all_figures(
    visualization_data,
    tmp_path
):

    paths = generate_simulation_figures(
        **visualization_data,
        output_dir=tmp_path
    )

    assert set(paths) == {
        "multispectral_comparison",
        "stellar_spectra",
        "captured_power",
        "stellar_contrast",
        "temporal_sequence",
        "temporal_average"
    }

    for path in paths.values():

        assert path.exists()

        assert path.stat().st_size > 0


# Speckle disabled
def test_figures_without_speckle(
    visualization_data,
    tmp_path
):

    data = visualization_data

    data["products"].pop("speckle")

    data["diagnostics"].pop("speckle")

    data["times"] = None

    paths = generate_simulation_figures(
        **data,
        output_dir=tmp_path
    )

    assert len(paths) == 4

    assert "temporal_sequence" not in paths

    assert "temporal_average" not in paths


# Figures for a single-star system
def test_single_star_figures(
    visualization_data,
    tmp_path
):

    data = visualization_data

    data["config"] = replace(
        data["config"],
        star_b_id=None,
        separation_arcsec=0.0
    )

    data["power_b"] = np.zeros(8)

    data["products"].pop("speckle")

    data["times"] = None

    # Rebuild synthetic images and diagnostics
    # for the single-star input power.

    data["products"] = {
        name: cube / 1.5
        for name, cube in data["products"].items()
    }

    data["diagnostics"] = {
        name: summarize_captured_power(
            cube,
            data["power_a"]
        )
        for name, cube in data["products"].items()
    }

    paths = generate_simulation_figures(
        **data,
        output_dir=tmp_path
    )

    assert set(paths) == {
        "multispectral_comparison",
        "stellar_spectra",
        "captured_power"
    }


# Visualization does not modify data
def test_visualization_preserves_data(
    visualization_data,
    tmp_path
):

    data = visualization_data

    original = {
        name: cube.copy()
        for name, cube in data["products"].items()
    }

    plot_imaging_products(
        data["products"],
        data["wavelengths"],
        data["config"],
        tmp_path / "comparison.png"
    )

    for name, cube in data["products"].items():

        np.testing.assert_array_equal(
            cube,
            original[name]
        )


# Figures are closed after saving
def test_figures_are_closed(
    visualization_data,
    tmp_path
):

    existing_figures = set(
        plt.get_fignums()
    )

    generate_simulation_figures(
        **visualization_data,
        output_dir=tmp_path
    )

    assert set(
        plt.get_fignums()
    ) == existing_figures


# Overwrite protection

def test_figure_overwrite_protection(
    visualization_data,
    tmp_path
):

    existing = (
        tmp_path / "multispectral_comparison.png"
    )

    existing.write_bytes(b"existing figure")

    with pytest.raises(FileExistsError):

        generate_simulation_figures(
            **visualization_data,
            output_dir=tmp_path
        )

    assert existing.read_bytes() == b"existing figure"
