import numpy as np

from src.config import SimulationConfig
from src.optics import build_optical_system
from src.sources import create_stellar_wavefront
from src.propagation import (
    create_propagator,
    propagate_wavefront,
    form_system_image,
    generate_multispectral_cube
)


def setup_system():
    config = SimulationConfig(
        enable_turbulence=False
    )

    pupil, aperture, focal = (
        build_optical_system(config)
    )

    propagator = create_propagator(pupil, focal)

    return config, pupil, aperture, focal, propagator


def test_propagation_shape():
    config, pupil, aperture, focal, prop = setup_system()

    wf = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0
    )

    result = propagate_wavefront(wf, prop)

    assert result.intensity.shaped.shape == (
        config.image_pixels,
        config.image_pixels
    )


def test_power_conservation():
    _, pupil, aperture, _, prop = setup_system()

    wf = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0
    )

    result = propagate_wavefront(wf, prop)

    # Allow for finite focal-plane truncation.
    assert np.isclose(
        result.total_power,
        wf.total_power,
        rtol=0.05
    )


def test_angular_displacement():
    config, pupil, aperture, focal, prop = setup_system()

    wf_a = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0
    )

    wf_b = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0,
        position=(config.separation_rad, 0)
    )

    image_a = propagate_wavefront(wf_a, prop).intensity
    image_b = propagate_wavefront(wf_b, prop).intensity

    x_a = np.sum(focal.x * image_a) / np.sum(image_a)
    x_b = np.sum(focal.x * image_b) / np.sum(image_b)

    measured_shift = x_b - x_a

    assert np.isclose(
        measured_shift,
        config.separation_rad,
        atol=config.pixel_scale_rad / 2,
        rtol=0
    )


def test_incoherent_addition():
    _, pupil, aperture, _, prop = setup_system()

    wf_a = create_stellar_wavefront(
        pupil, aperture, 553e-9, 1.0
    )

    wf_b = create_stellar_wavefront(
        pupil, aperture, 553e-9, 0.5
    )

    single = propagate_wavefront(
        wf_a, prop
    ).intensity.shaped

    combined = form_system_image(wf_a, wf_b, prop)

    np.testing.assert_allclose(
        combined,
        1.5 * single,
        rtol=1e-6
    )


def test_wavelength_scaling():
    _, pupil, aperture, focal, prop = setup_system()

    def half_max_radius(wavelength):
        wf = create_stellar_wavefront(
            pupil, aperture, wavelength, 1.0
        )

        intensity = propagate_wavefront(
            wf, prop
        ).intensity

        radius = np.hypot(focal.x, focal.y)

        return np.max(
            radius[intensity >= intensity.max() / 2]
        )

    radius_short = half_max_radius(335e-9)
    radius_long = half_max_radius(1042e-9)

    assert radius_long > radius_short


def test_multispectral_cube():
    config, pupil, aperture, focal, _ = setup_system()

    wavelengths = np.array([335e-9, 553e-9, 1042e-9])

    cube = generate_multispectral_cube(
        config,
        pupil,
        aperture,
        focal,
        wavelengths,
        np.ones(3),
        np.array([0.1, 0.9, 2.7])
    )

    assert cube.shape == (
        3,
        config.image_pixels,
        config.image_pixels
    )

    assert np.all(np.isfinite(cube))
    assert np.all(cube >= 0)

def test_single_star_image():

    _, pupil, aperture, _, prop = setup_system()

    wf_a = create_stellar_wavefront(
        pupil,
        aperture,
        553e-9,
        1.0
    )

    expected = propagate_wavefront(
        wf_a, prop
    ).intensity.shaped

    result = form_system_image(
        wf_a,
        None,
        prop
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-6
    )

def test_single_star_multispectral_cube():

    config, pupil, aperture, focal, _ = setup_system()

    config.star_b_id = None
    config.separation_arcsec = 0.0

    wavelengths = np.array([
        335e-9,
        553e-9,
        1042e-9
    ])

    power_a = np.array([1.4, 1.0, 0.8])
    power_b = np.zeros(3)

    cube = generate_multispectral_cube(
        config,
        pupil,
        aperture,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    assert cube.shape == (
        3,
        config.image_pixels,
        config.image_pixels
    )

    assert np.all(np.isfinite(cube))
    assert np.all(cube >= 0)