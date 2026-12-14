import numpy as np
import pytest

from src.config import SimulationConfig

from src.optics import create_focal_grid

from src.photometry import (
    load_bands,
    load_catalog,
    get_star,
    get_source_powers
)

from src.ground_truth import (
    angular_to_pixel,
    deposit_point_source,
    generate_ground_truth_cube
)


# =================================================
# Shared test fixtures
# =================================================

@pytest.fixture
def config():

    return SimulationConfig(
        image_pixels=128,
        pixel_scale_arcsec=0.012
    )


@pytest.fixture
def focal(config):

    return create_focal_grid(config)


@pytest.fixture
def wavelengths():

    return load_bands()


@pytest.fixture
def binary_powers():

    catalog = load_catalog()

    star_a = get_star(catalog, "SA94_06")
    star_b = get_star(catalog, "SA94_07")

    return get_source_powers(
        star_a,
        star_b,
        normalization="reference_v"
    )


# =================================================
# 1. Coordinate conversion
# =================================================

def test_center_position(focal):

    pixel_x, pixel_y = angular_to_pixel(
        (0.0, 0.0),
        focal
    )

    np.testing.assert_allclose(
        [pixel_x, pixel_y],
        [63.5, 63.5]
    )


def test_angular_displacement(config, focal):

    separation = config.separation_rad

    pixel_x, pixel_y = angular_to_pixel(
        (separation, 0.0),
        focal
    )

    expected_x = (
        63.5
        + config.separation_arcsec
        / config.pixel_scale_arcsec
    )

    np.testing.assert_allclose(
        [pixel_x, pixel_y],
        [expected_x, 63.5]
    )


# =================================================
# 2. Point-source deposition
# =================================================

def test_integer_pixel_deposition():

    image = np.zeros((16, 16))

    deposit_point_source(
        image,
        pixel_x=5.0,
        pixel_y=7.0,
        power=2.0
    )

    assert image[7, 5] == 2.0

    assert np.count_nonzero(image) == 1

    assert np.isclose(image.sum(), 2.0)


def test_subpixel_deposition():

    image = np.zeros((16, 16))

    deposit_point_source(
        image,
        pixel_x=5.5,
        pixel_y=7.5,
        power=1.0
    )

    np.testing.assert_allclose(
        image[7:9, 5:7],
        np.full((2, 2), 0.25)
    )

    assert np.isclose(image.sum(), 1.0)


def test_subpixel_centroid():

    image = np.zeros((16, 16))

    true_x = 5.33
    true_y = 7.25

    deposit_point_source(
        image,
        pixel_x=true_x,
        pixel_y=true_y,
        power=2.0
    )

    y, x = np.indices(image.shape)

    measured_x = np.sum(
        x * image
    ) / image.sum()

    measured_y = np.sum(
        y * image
    ) / image.sum()

    np.testing.assert_allclose(
        [measured_x, measured_y],
        [true_x, true_y]
    )


def test_source_outside_image():

    image = np.zeros((16, 16))

    with pytest.raises(ValueError):

        deposit_point_source(
            image,
            pixel_x=-2.0,
            pixel_y=5.0,
            power=1.0
        )


# =================================================
# 3. Multispectral cube
# =================================================

def test_ground_truth_shape(
    config,
    focal,
    wavelengths,
    binary_powers
):

    power_a, power_b = binary_powers

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    assert cube.shape == (8, 128, 128)

    assert cube.dtype == np.float32

    assert np.all(np.isfinite(cube))

    assert np.all(cube >= 0)


def test_binary_power_conservation(
    config,
    focal,
    wavelengths,
    binary_powers
):

    power_a, power_b = binary_powers

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    measured_power = cube.sum(
        axis=(-2, -1),
        dtype=np.float64
    )

    np.testing.assert_allclose(
        measured_power,
        power_a + power_b,
        rtol=1e-6
    )


def test_single_star(
    wavelengths
):

    config = SimulationConfig(
        star_a_id="SA94_06",
        star_b_id=None,
        separation_arcsec=0.0
    )

    focal = create_focal_grid(config)

    power_a = np.ones(8)
    power_b = np.zeros(8)

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    np.testing.assert_allclose(
        cube.sum(axis=(-2, -1)),
        power_a
    )

    # The centered source occupies four pixels
    # on an even-sized detector.

    assert np.count_nonzero(cube[0]) == 4


def test_spectral_power_preservation(
    wavelengths
):

    config = SimulationConfig(
        star_b_id=None,
        separation_arcsec=0.0
    )

    focal = create_focal_grid(config)

    power_a = np.linspace(0.5, 2.0, 8)
    power_b = np.zeros(8)

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    np.testing.assert_allclose(
        cube.sum(axis=(-2, -1)),
        power_a,
        rtol=1e-6
    )


# =================================================
# 4. Binary geometry
# =================================================

@pytest.mark.parametrize(
    "angle",
    [0.0, 90.0, 45.0, 180.0]
)
def test_binary_geometry(
    wavelengths,
    angle
):

    config = SimulationConfig(
        separation_arcsec=0.10,
        position_angle_deg=angle
    )

    focal = create_focal_grid(config)

    power_a = np.ones(8)
    power_b = np.ones(8)

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    image = cube[0].astype(np.float64)

    # Remove the known primary contribution.

    primary = np.zeros_like(image)

    center_x, center_y = angular_to_pixel(
        (0.0, 0.0),
        focal
    )

    deposit_point_source(
        primary,
        center_x,
        center_y,
        power=1.0
    )

    secondary = image - primary

    x = np.asarray(focal.x).reshape(image.shape)
    y = np.asarray(focal.y).reshape(image.shape)

    measured_x = (
        np.sum(x * secondary)
        / secondary.sum()
    )

    measured_y = (
        np.sum(y * secondary)
        / secondary.sum()
    )

    expected_x = (
        config.separation_rad
        * np.cos(np.deg2rad(angle))
    )

    expected_y = (
        config.separation_rad
        * np.sin(np.deg2rad(angle))
    )

    np.testing.assert_allclose(
        [measured_x, measured_y],
        [expected_x, expected_y],
        rtol=1e-6,
        atol=1e-13
    )


# =================================================
# 5. Invalid inputs
# =================================================

def test_invalid_single_star_power(wavelengths):

    config = SimulationConfig(
        star_b_id=None
    )

    focal = create_focal_grid(config)

    with pytest.raises(ValueError):

        generate_ground_truth_cube(
            config,
            focal,
            wavelengths,
            np.ones(8),
            np.ones(8)
        )