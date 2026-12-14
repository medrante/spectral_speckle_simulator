import matplotlib

matplotlib.use("Agg")

import numpy as np

from src.config import SimulationConfig
from src.simulation import run_simulation


# =================================================
# 1. End-to-end simulation
# =================================================

def test_end_to_end(tmp_path):

    config = SimulationConfig(
        pupil_pixels=64,
        image_pixels=64,

        enable_turbulence=True,

        num_exposures=2,
        exposure_time=0.005,

        long_exposure_time=0.015,
        long_exposure_time_step=0.005,

        save_ground_truth=False,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=True,
        save_figures=False
    )

    result = run_simulation(
        config,
        output_dir=tmp_path
    )

    products = result["products"]

    clean = products["diffraction_limited"]
    long = products["long_exposure"]
    data = products["speckle"]

    # Verify all requested products exist.

    assert set(products) == {
        "diffraction_limited",
        "long_exposure",
        "speckle"
    }

    # Verify output dimensions.

    assert clean.shape == (8, 64, 64)

    assert long.shape == (8, 64, 64)

    assert data.shape == (2, 8, 64, 64)

    # Verify numerical integrity.

    for cube in products.values():

        assert cube.dtype == np.float32

        assert np.all(np.isfinite(cube))

        assert np.all(cube >= 0)

        assert np.any(cube > 0)

    # Turbulence should change the speckle
    # pattern between consecutive samples.

    assert not np.allclose(
        data[0],
        data[1],
        atol=0,
        rtol=1e-5
    )

    # Verify atmospheric degradation.

    assert not np.allclose(
        clean,
        long,
        atol=0,
        rtol=1e-5
    )

    # Verify temporal sampling.

    np.testing.assert_allclose(
        result["times"],
        [0.0, 0.005]
    )


# =================================================
# 2. Simulation without turbulence
# =================================================

def test_no_turbulence(tmp_path):

    config = SimulationConfig(
        pupil_pixels=64,
        image_pixels=64,

        enable_turbulence=False,

        num_exposures=2,
        exposure_time=0.005,

        long_exposure_time=0.015,
        long_exposure_time_step=0.005,

        save_ground_truth=False,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=True,
        save_figures=False
    )

    result = run_simulation(
        config,
        output_dir=tmp_path
    )

    products = result["products"]

    clean = products["diffraction_limited"]
    long = products["long_exposure"]
    data = products["speckle"]

    # Consecutive frames should be identical
    # without atmospheric turbulence or noise.

    np.testing.assert_allclose(
        data[0],
        data[1]
    )

    # Long exposure should equal the
    # diffraction-limited baseline.

    np.testing.assert_allclose(
        clean,
        long
    )

    # Each temporal frame should also equal
    # the diffraction-limited baseline.

    for frame in data:

        np.testing.assert_allclose(
            frame,
            clean
        )
