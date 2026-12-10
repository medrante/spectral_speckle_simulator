import matplotlib

matplotlib.use("Agg")

import numpy as np
from astropy.io import fits

from src.config import SimulationConfig
from main import run_simulation


def test_end_to_end(tmp_path):

    config = SimulationConfig(
        pupil_pixels=64,
        image_pixels=64,
        num_exposures=2,
        enable_turbulence=True
    )

    data = run_simulation(
        config,
        output_dir=tmp_path
    )

    assert data.shape == (2, 8, 64, 64)

    assert data.dtype == np.float32

    assert np.all(np.isfinite(data))

    assert np.all(data >= 0)

    assert not np.allclose(
        data[0],
        data[1],
        atol=0,
        rtol=1e-5
    )

    fits_path = (
        tmp_path / "multispectral_speckle.fits"
    )

    assert fits_path.exists()

    with fits.open(fits_path) as hdul:

        np.testing.assert_array_equal(
            hdul[0].data,
            data
        )

        assert hdul[0].header["TURB"]

    for filename in [
        "stellar_contrast.png",
        "multispectral_comparison.png",
        "temporal_sequence.png",
        "temporal_average.png"
    ]:

        assert (tmp_path / filename).exists()


def test_no_turbulence(tmp_path):

    config = SimulationConfig(
        pupil_pixels=64,
        image_pixels=64,
        num_exposures=2,
        enable_turbulence=False
    )

    data = run_simulation(
        config,
        output_dir=tmp_path
    )

    np.testing.assert_allclose(
        data[0],
        data[1]
    )