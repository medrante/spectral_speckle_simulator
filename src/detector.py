import numpy as np


def intensity_to_pixel_power(intensity, focal_grid):
    """Convert sampled intensity into approximate pixel power."""

    intensity = np.asarray(intensity, dtype=np.float64)

    if intensity.shape[-2:] != tuple(focal_grid.shape):
        raise ValueError(
            "Image dimensions must match the focal grid."
        )

    weights = np.asarray(focal_grid.weights)

    if weights.size == 1:
        pixel_power = intensity * weights.item()

    else:
        weights = weights.reshape(
            tuple(focal_grid.shape)
        )

        pixel_power = intensity * weights

    return pixel_power


def detect(intensity, focal_grid):
    """Simulate an ideal noiseless detector.
    Currently only converts intensity to pixel power.
    TODO: include photon shot noise, read noise, quantum efficiency,
    saturation, and dark current."""

    pixel_power = intensity_to_pixel_power(
        intensity,
        focal_grid
    )

    return pixel_power.astype(np.float32)


def get_total_detected_power(detector_data):
    """Calculate total detected power for each image."""

    return np.sum(
        detector_data,
        axis=(-2, -1),
        dtype=np.float64
    )