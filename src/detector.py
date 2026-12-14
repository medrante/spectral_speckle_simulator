import warnings

import numpy as np


# 1. Convert intensity into pixel power

def intensity_to_pixel_power(intensity, focal_grid):
    """Convert sampled intensity into approximate pixel power."""

    intensity = np.asarray(
        intensity,
        dtype=np.float64
    )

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


# 2. Ideal detector
def detect(intensity, focal_grid):
    """Simulate an ideal noiseless detector."""

    pixel_power = intensity_to_pixel_power(
        intensity,
        focal_grid
    )

    return pixel_power.astype(np.float32)


# 3. Total detected power
def get_total_detected_power(detector_data):
    """Calculate total detected power for each image."""

    return np.sum(
        detector_data,
        axis=(-2, -1),
        dtype=np.float64
    )


# 4. Captured-power fraction
def get_captured_power_fraction(
    detector_data,
    expected_power
):
    """Calculate captured power divided by input power.

    Supported input shapes:

        (bands, y, x)
        (time, bands, y, x)

    Output shapes:

        (bands,)
        (time, bands)
    """

    detector_data = np.asarray(detector_data)

    expected_power = np.asarray(
        expected_power,
        dtype=np.float64
    )

    if detector_data.ndim not in (3, 4):

        raise ValueError(
            "Expected a 3D cube or 4D sequence."
        )

    if detector_data.size == 0:

        raise ValueError("Image data cannot be empty.")

    if expected_power.ndim != 1:

        raise ValueError(
            "Expected power must be a 1D spectral array."
        )

    if detector_data.shape[-3] != len(expected_power):

        raise ValueError(
            "Spectral dimensions do not match."
        )

    if (
        not np.all(np.isfinite(expected_power))
        or np.any(expected_power <= 0)
    ):

        raise ValueError(
            "Expected powers must be finite and positive."
        )

    if (
        not np.all(np.isfinite(detector_data))
        or np.any(detector_data < 0)
    ):

        raise ValueError(
            "Detector data must be finite and nonnegative."
        )

    captured_power = get_total_detected_power(
        detector_data
    )

    fraction = captured_power / expected_power

    if not np.all(np.isfinite(fraction)):

        raise ValueError(
            "Captured-power fraction is nonfinite."
        )

    return fraction


# 5. Validate captured power
def validate_captured_power(
    fraction,
    product_type,
    tolerance=0.05
):
    """Validate captured-power fractions.

    Ground truth must conserve input power.

    Propagated images may lose power because of
    the finite detector field of view.

    Excess power beyond the numerical tolerance
    generates a warning.
    """

    fraction = np.asarray(
        fraction,
        dtype=np.float64
    )

    valid_products = (
        "ground_truth",
        "diffraction_limited",
        "long_exposure",
        "speckle"
    )

    if product_type not in valid_products:

        raise ValueError("Unknown imaging product.")

    if (
        not np.isfinite(tolerance)
        or tolerance < 0
    ):

        raise ValueError("Invalid power tolerance.")

    if (
        fraction.size == 0
        or not np.all(np.isfinite(fraction))
        or np.any(fraction < 0)
    ):

        raise ValueError(
            "Invalid captured-power fraction."
        )

    # Ground truth must conserve power.

    if product_type == "ground_truth":

        if not np.allclose(
            fraction,
            1.0,
            rtol=1e-6,
            atol=0
        ):

            raise RuntimeError(
                "Ground truth does not conserve input power."
            )

        return

    # Propagated images cannot physically gain power.
    # Small numerical integration errors are tolerated.

    if np.any(fraction > 1.0 + tolerance):

        warnings.warn(
            f"{product_type}: captured power exceeds "
            f"input power. Maximum fraction = "
            f"{fraction.max():.4f}",
            RuntimeWarning,
            stacklevel=2
        )

    # Zero captured power indicates a potentially
    # invalid observation or an off-detector source.

    if np.any(fraction == 0):

        warnings.warn(
            f"{product_type}: at least one image "
            "contains zero captured power.",
            RuntimeWarning,
            stacklevel=2
        )


# 6. Summarize captured power
# this will be mostly for speckle and to see how much captured power 
# varies with admosphere
def summarize_captured_power(
    detector_data,
    expected_power
):
    """Return spectral and temporal power statistics."""

    captured_power = get_total_detected_power(
        detector_data
    )

    fraction = get_captured_power_fraction(
        detector_data,
        expected_power
    )

    if fraction.ndim == 2:

        # Speckle sequence:
        # calculate statistics over the time axis.

        mean_fraction = fraction.mean(axis=0)

        std_fraction = fraction.std(axis=0)

        min_fraction = fraction.min(axis=0)

        max_fraction = fraction.max(axis=0)

    else:

        # Static multispectral cube.

        mean_fraction = fraction.copy()

        std_fraction = np.zeros_like(fraction)

        min_fraction = fraction.copy()

        max_fraction = fraction.copy()

    return {
        "captured_power": captured_power,
        "fraction": fraction,
        "mean_fraction": mean_fraction,
        "std_fraction": std_fraction,
        "min_fraction": min_fraction,
        "max_fraction": max_fraction
    }
