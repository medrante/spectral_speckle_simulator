import matplotlib

matplotlib.use("Agg")

import numpy as np

from src.config import SimulationConfig
from src.photometry import load_bands
from src.visualization import (
    get_extent,
    display_stretch,
    plot_stellar_contrast,
    plot_multispectral_comparison,
    plot_temporal_sequence,
    plot_temporal_average
)


def test_extent():

    config = SimulationConfig()

    np.testing.assert_allclose(
        get_extent(config),
        [-2.56, 2.56, -2.56, 2.56]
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