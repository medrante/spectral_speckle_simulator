import numpy as np

from src.config import SimulationConfig
from src.optics import build_optical_system
from src.sources import create_stellar_wavefront
from src.atmosphere import (
    create_atmosphere,
    evolve_atmosphere,
    apply_turbulence,
    get_atmospheric_phase
)


def setup_atmosphere(enabled=True):

    config = SimulationConfig(
        enable_turbulence=enabled,
        pupil_pixels=64
    )

    pupil, aperture, _ = build_optical_system(config)

    layer = create_atmosphere(config, pupil)

    return config, pupil, aperture, layer


def test_atmosphere_disabled():

    _, _, _, layer = setup_atmosphere(False)

    assert layer is None


def test_phase_screen_shape():

    _, pupil, _, layer = setup_atmosphere()

    phase = get_atmospheric_phase(layer, 553e-9)

    assert phase.shape == (pupil.size,)
    assert np.all(np.isfinite(phase))
    assert np.std(phase) > 0


def test_phase_wavelength_scaling():

    _, _, _, layer = setup_atmosphere()

    wavelength_a = 553e-9
    wavelength_b = 1042e-9

    phase_a = get_atmospheric_phase(
        layer, wavelength_a
    )

    phase_b = get_atmospheric_phase(
        layer, wavelength_b
    )

    np.testing.assert_allclose(
        phase_a * wavelength_a,
        phase_b * wavelength_b,
        rtol=1e-6,
        atol=1e-12
    )


def test_turbulence_preserves_power():

    _, pupil, aperture, layer = setup_atmosphere()

    wf = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0
    )

    distorted = apply_turbulence(wf, layer)

    assert np.isclose(
        distorted.total_power,
        1.0,
        rtol=1e-6
    )

    np.testing.assert_allclose(
        distorted.intensity,
        wf.intensity,
        rtol=1e-6
    )

    assert not np.allclose(
        distorted.electric_field,
        wf.electric_field
    )


def test_temporal_evolution():

    _, _, _, layer = setup_atmosphere()

    evolve_atmosphere(layer, 0.0)

    phase_before = get_atmospheric_phase(
        layer, 553e-9
    ).copy()

    evolve_atmosphere(layer, 0.005)

    phase_after = get_atmospheric_phase(
        layer, 553e-9
    )

    assert not np.allclose(
        phase_before,
        phase_after
    )


def test_reproducibility():

    _, _, _, layer = setup_atmosphere()

    phase_before = get_atmospheric_phase(
        layer, 553e-9
    ).copy()

    evolve_atmosphere(layer, 0.005)

    layer.reset(make_independent_realization=False)

    phase_after = get_atmospheric_phase(
        layer, 553e-9
    )

    np.testing.assert_allclose(
        phase_before,
        phase_after
    )
