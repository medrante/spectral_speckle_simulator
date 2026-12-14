import numpy as np

from src.config import SimulationConfig
from src.sources import get_star_positions


# =================================================
# 1. Convert angular position to pixel coordinates
# =================================================

def angular_to_pixel(position, focal_grid):
    """Convert angular coordinates in radians to
    fractional pixel coordinates.
    """

    theta_x, theta_y = position

    x = np.asarray(focal_grid.x).reshape(
        tuple(focal_grid.shape)
    )

    y = np.asarray(focal_grid.y).reshape(
        tuple(focal_grid.shape)
    )

    x_axis = x[0, :]
    y_axis = y[:, 0]

    dx = x_axis[1] - x_axis[0]
    dy = y_axis[1] - y_axis[0]

    pixel_x = (theta_x - x_axis[0]) / dx
    pixel_y = (theta_y - y_axis[0]) / dy

    return pixel_x, pixel_y


# =================================================
# 2. Deposit a point source into an image
# =================================================

def deposit_point_source(
    image,
    pixel_x,
    pixel_y,
    power
):
    """Deposit stellar power using bilinear weights."""

    if not np.isfinite(power) or power < 0:
        raise ValueError(
            "Source power must be finite and nonnegative."
        )

    if not np.all(np.isfinite([pixel_x, pixel_y])):
        raise ValueError(
            "Pixel coordinates must be finite."
        )

    if power == 0:
        return image

    height, width = image.shape

    if not (
        0 <= pixel_x <= width - 1
        and 0 <= pixel_y <= height - 1
    ):
        raise ValueError(
            "Source position is outside the supported image area."
        )

    # Lower neighboring pixel indices.

    x0 = int(np.floor(pixel_x))
    y0 = int(np.floor(pixel_y))

    # Fractional position between pixel centers.

    dx = pixel_x - x0
    dy = pixel_y - y0

    # Neighboring pixels and corresponding weights.

    neighbors = [
        (x0,     y0,     (1 - dx) * (1 - dy)),
        (x0 + 1, y0,     dx * (1 - dy)),
        (x0,     y0 + 1, (1 - dx) * dy),
        (x0 + 1, y0 + 1, dx * dy)
    ]

    for x, y, weight in neighbors:

        if weight == 0:
            continue

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                "Source deposition extends outside the image."
            )

        image[y, x] += power * weight

    return image


# =================================================
# 3. Generate multispectral ground truth
# =================================================

def generate_ground_truth_cube(
    config: SimulationConfig,
    focal_grid,
    wavelengths,
    power_a,
    power_b
):
    """Generate a ground-truth multispectral cube
    containing ideal stellar point sources.

    Output shape:
        (spectral bands, image height, image width)

    Output units:
        Relative stellar power per pixel.
    """

    wavelengths = np.asarray(wavelengths, dtype=float)
    power_a = np.asarray(power_a, dtype=float)
    power_b = np.asarray(power_b, dtype=float)

    # Validate inputs.

    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("Invalid wavelength array.")

    if (
        not np.all(np.isfinite(wavelengths))
        or np.any(wavelengths <= 0)
    ):
        raise ValueError("Invalid wavelengths.")

    if power_a.shape != wavelengths.shape:
        raise ValueError(
            "Star A powers must match wavelengths."
        )

    if power_b.shape != wavelengths.shape:
        raise ValueError(
            "Star B powers must match wavelengths."
        )

    if (
        not np.all(np.isfinite(power_a))
        or np.any(power_a <= 0)
    ):
        raise ValueError("Invalid primary source powers.")

    if not np.all(np.isfinite(power_b)):
        raise ValueError("Invalid secondary source powers.")

    if config.star_b_id is None:

        if np.any(power_b != 0):
            raise ValueError(
                "Single-star systems require zero secondary power."
            )

    elif np.any(power_b <= 0):

        raise ValueError(
            "Binary systems require positive secondary powers."
        )

    expected_shape = (
        config.image_pixels,
        config.image_pixels
    )

    if tuple(focal_grid.shape) != expected_shape:
        raise ValueError(
            "Focal grid dimensions do not match configuration."
        )

    if config.image_pixels < 2:
        raise ValueError(
            "Ground truth requires at least two pixels per axis."
        )

    # Retrieve the true angular positions.

    position_a, position_b = get_star_positions(config)

    pixel_a = angular_to_pixel(
        position_a,
        focal_grid
    )

    pixel_b = None

    if position_b is not None:

        pixel_b = angular_to_pixel(
            position_b,
            focal_grid
        )

    # Allocate the multispectral cube.

    cube = np.zeros(
        (
            len(wavelengths),
            config.image_pixels,
            config.image_pixels
        ),
        dtype=np.float64
    )

    # Deposit stellar power independently in each band.

    for i in range(len(wavelengths)):

        deposit_point_source(
            cube[i],
            pixel_a[0],
            pixel_a[1],
            power_a[i]
        )

        if pixel_b is not None:

            deposit_point_source(
                cube[i],
                pixel_b[0],
                pixel_b[1],
                power_b[i]
            )

    return cube.astype(np.float32)
