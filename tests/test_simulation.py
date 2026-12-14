
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from astropy.io import fits

from src.config import SimulationConfig
from src.simulation import run_simulation


# =================================================
# Shared configuration
# =================================================

@pytest.fixture
def config():

    return SimulationConfig(
        star_a_id="SA94_06",
        star_b_id="SA94_07",

        separation_arcsec=0.10,

        pupil_pixels=64,
        image_pixels=64,

        enable_turbulence=True,

        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=False,
        save_figures=False,

        long_exposure_time=0.015,
        long_exposure_time_step=0.005,

        num_exposures=2,
        exposure_time=0.005
    )


# Single- and binary-star simulations
@pytest.mark.parametrize(
    "star_b_id",
    [None, "SA94_07"]
)
def test_simulation(config, star_b_id):

    config = replace(
        config,
        star_b_id=star_b_id,
        separation_arcsec=(
            0.0 if star_b_id is None else 0.10
        )
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    products = result["products"]

    assert set(products) == {
        "ground_truth",
        "diffraction_limited",
        "long_exposure"
    }

    for cube in products.values():

        assert cube.shape == (8, 64, 64)

        assert np.all(np.isfinite(cube))

        assert np.all(cube >= 0)

        assert np.any(cube > 0)

    assert result["power_a"].shape == (8,)
    assert result["power_b"].shape == (8,)

    assert result["times"] is None
    assert result["paths"] == {}

    if star_b_id is None:

        assert np.all(result["power_b"] == 0)

    else:

        assert np.all(result["power_b"] > 0)


# Ground-truth-only simulation
def test_ground_truth_only(config):

    config = replace(
        config,
        save_ground_truth=True,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False
    )

    with (
        patch(
            "src.simulation.create_propagator"
        ) as propagator_mock,

        patch(
            "src.simulation.create_atmosphere"
        ) as atmosphere_mock,

        patch(
            "src.simulation.detect"
        ) as detector_mock,

        patch(
            "src.simulation.generate_multispectral_cube"
        ) as propagation_mock
    ):

        result = run_simulation(
            config,
            export_fits=False
        )

    assert set(result["products"]) == {
        "ground_truth"
    }

    propagator_mock.assert_not_called()
    atmosphere_mock.assert_not_called()
    detector_mock.assert_not_called()
    propagation_mock.assert_not_called()

    cube = result["products"]["ground_truth"]

    expected_power = (
        result["power_a"] + result["power_b"]
    )

    measured_power = cube.sum(
        axis=(-2, -1),
        dtype=np.float64
    )

    np.testing.assert_allclose(
        measured_power,
        expected_power,
        rtol=1e-6
    )


# Ground truth disabled
def test_ground_truth_disabled(config):

    config = replace(
        config,
        save_ground_truth=False,
        save_long_exposure=False
    )

    with patch(
        "src.simulation.generate_ground_truth_cube"
    ) as ground_truth_mock:

        result = run_simulation(
            config,
            export_fits=False
        )

    ground_truth_mock.assert_not_called()

    assert "ground_truth" not in result["products"]


# No-turbulence consistency
def test_no_turbulence(config):

    config = replace(
        config,
        enable_turbulence=False
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    clean = result["products"]["diffraction_limited"]

    long = result["products"]["long_exposure"]

    np.testing.assert_allclose(
        clean,
        long,
        rtol=1e-6,
        atol=0
    )


# Speckle disabled
def test_speckle_disabled(config):

    with patch(
        "src.simulation.generate_speckle_sequence"
    ) as speckle_mock:

        result = run_simulation(
            config,
            export_fits=False
        )

    speckle_mock.assert_not_called()

    assert "speckle" not in result["products"]

    assert "long_exposure" in result["products"]

    assert result["times"] is None


# Speckle enabled
def test_speckle_enabled(config):

    config = replace(
        config,
        enable_turbulence=False,

        save_ground_truth=False,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=True
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    assert set(result["products"]) == {
        "speckle"
    }

    data = result["products"]["speckle"]

    assert data.shape == (2, 8, 64, 64)

    np.testing.assert_allclose(
        result["times"],
        [0.0, 0.005]
    )

    np.testing.assert_allclose(
        data[0],
        data[1]
    )


# Long exposure only
def test_long_exposure_only(config):

    config = replace(
        config,
        save_ground_truth=False,
        save_diffraction_limited=False,
        save_long_exposure=True,
        save_speckle=False
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    assert set(result["products"]) == {
        "long_exposure"
    }


# Diffraction-limited only
def test_diffraction_limited_only(config):

    config = replace(
        config,
        save_ground_truth=False,
        save_diffraction_limited=True,
        save_long_exposure=False,
        save_speckle=False
    )

    with (
        patch(
            "src.simulation.create_atmosphere"
        ) as atmosphere_mock,

        patch(
            "src.simulation.simulate_long_exposure_cube"
        ) as long_mock,

        patch(
            "src.simulation.generate_speckle_sequence"
        ) as speckle_mock
    ):

        result = run_simulation(
            config,
            export_fits=False
        )

    atmosphere_mock.assert_not_called()
    long_mock.assert_not_called()
    speckle_mock.assert_not_called()

    assert set(result["products"]) == {
        "diffraction_limited"
    }


# No imaging products selected
def test_no_imaging_products(config):

    config = replace(
        config,
        save_ground_truth=False,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False
    )

    with pytest.raises(
        ValueError,
        match="At least one imaging product"
    ):

        run_simulation(
            config,
            export_fits=False
        )


# Unimplemented physical effects
@pytest.mark.parametrize(
    "effect",
    ["enable_noise", "enable_extinction"]
)
def test_unimplemented_effects(config, effect):

    config = replace(
        config,
        **{effect: True}
    )

    with pytest.raises(NotImplementedError):

        run_simulation(
            config,
            export_fits=False
        )


# Atmospheric degradation
def test_atmospheric_degradation(config):

    config = replace(
        config,
        star_b_id=None,
        separation_arcsec=0.0,
        enable_turbulence=True,
        save_ground_truth=False
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    clean = result["products"]["diffraction_limited"]

    long = result["products"]["long_exposure"]

    relative_difference = (
        np.linalg.norm(long - clean)
        / np.linalg.norm(clean)
    )

    assert relative_difference > 1e-6


# Export all four imaging products
def test_export_all_products(config, tmp_path):

    config = replace(
        config,
        enable_turbulence=False,
        save_speckle=True
    )

    result = run_simulation(
        config,
        output_dir=tmp_path,
        export_fits=True
    )

    expected_products = {
        "ground_truth",
        "diffraction_limited",
        "long_exposure",
        "speckle"
    }

    assert set(result["products"]) == expected_products

    assert set(result["paths"]) == expected_products

    assert len(list(tmp_path.glob("*.fits"))) == 4

    for name, path in result["paths"].items():

        assert path.exists()

        with fits.open(path, checksum=True) as hdul:

            hdul.verify("exception")

            np.testing.assert_array_equal(
                hdul[0].data,
                result["products"][name]
            )

            assert hdul[0].header["PRODTYPE"] == name

            assert "WAVELENGTHS" in hdul
            assert "SOURCES" in hdul
            assert "SOURCE_POWERS" in hdul

            assert ("TIMES" in hdul) == (
                name == "speckle"
            )

            for hdu in hdul:

                assert hdu.verify_checksum() == 1


# Single-star FITS integration
def test_single_star_export(config, tmp_path):

    config = replace(
        config,
        star_b_id=None,
        separation_arcsec=0.0,

        save_ground_truth=True,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False
    )

    result = run_simulation(
        config,
        output_dir=tmp_path
    )

    path = result["paths"]["ground_truth"]

    with fits.open(path) as hdul:

        assert hdul[0].header["NSTARS"] == 1

        assert hdul[0].header["LABEL"] == 0

        assert len(hdul["SOURCES"].data) == 1

        assert np.all(
            hdul["SOURCE_POWERS"].data["POWER_B"] == 0
        )


# Export disabled
def test_export_disabled(config, tmp_path):

    config = replace(
        config,
        save_ground_truth=True,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False
    )

    with patch(
        "src.simulation.save_fits"
    ) as export_mock:

        result = run_simulation(
            config,
            output_dir=tmp_path,
            export_fits=False
        )

    export_mock.assert_not_called()

    assert result["paths"] == {}

    assert not list(tmp_path.glob("*.fits"))


# Overwrite protection
def test_overwrite_protection(config, tmp_path):

    config = replace(
        config,
        save_ground_truth=True,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False
    )

    run_simulation(
        config,
        output_dir=tmp_path
    )

    with pytest.raises(FileExistsError):

        run_simulation(
            config,
            output_dir=tmp_path
        )

    result = run_simulation(
        config,
        output_dir=tmp_path,
        overwrite=True
    )

    assert result["paths"]["ground_truth"].exists()

def test_power_diagnostics(config):

    config = replace(
        config,
        enable_turbulence=False,
        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=True
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    diagnostics = result["power_diagnostics"]

    assert set(diagnostics) == set(
        result["products"]
    )

    np.testing.assert_allclose(
        diagnostics["ground_truth"]["fraction"],
        np.ones(8),
        rtol=1e-6
    )

    assert (
        diagnostics["speckle"]["fraction"].shape
        == (2, 8)
    )

    np.testing.assert_allclose(
        diagnostics["diffraction_limited"]["fraction"],
        diagnostics["long_exposure"]["fraction"],
        rtol=1e-6
    )

    np.testing.assert_allclose(
        diagnostics["speckle"]["mean_fraction"],
        diagnostics["diffraction_limited"]["fraction"],
        rtol=1e-6
    )

    np.testing.assert_allclose(
        diagnostics["speckle"]["std_fraction"],
        np.zeros(8),
        atol=1e-10
    )

def test_figures_enabled(config, tmp_path):

    config = replace(
        config,

        enable_turbulence=False,

        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=False,
        save_speckle=False,

        save_figures=True
    )

    result = run_simulation(
        config,
        output_dir=tmp_path,
        export_fits=False
    )

    assert len(result["figure_paths"]) == 4

    assert result["paths"] == {}

    for path in result["figure_paths"].values():

        assert path.exists()

        assert path.parent == tmp_path / "figures"


def test_figures_disabled(config, tmp_path):

    config = replace(
        config,

        save_ground_truth=True,
        save_diffraction_limited=False,
        save_long_exposure=False,
        save_speckle=False,

        save_figures=False
    )

    with patch(
        "src.simulation.generate_simulation_figures"
    ) as figures_mock:

        result = run_simulation(
            config,
            output_dir=tmp_path,
            export_fits=False
        )

    figures_mock.assert_not_called()

    assert result["figure_paths"] == {}

    assert not (tmp_path / "figures").exists()