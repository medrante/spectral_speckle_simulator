
"""Validate exported multispectral FITS products."""

from pathlib import Path

import numpy as np
from astropy.io import fits

folder = Path("output/example_system")

expected_shapes = {
    "ground_truth": (8, 128, 128),
    "diffraction_limited": (8, 128, 128),
    "speckle": (5, 8, 128, 128)
}

# Inspect each exported imaging product.
for product, expected_shape in expected_shapes.items():

    path = folder / f"{product}.fits"

    print(f"\n{'=' * 50}")
    print(product.upper())
    print("=" * 50)

    with fits.open(path, checksum=True) as hdul:

        # Validate FITS structure.
        hdul.verify("exception")

        data = hdul[0].data
        header = hdul[0].header

        # Verify image dimensions and numerical validity.
        assert data.shape == expected_shape
        assert np.all(np.isfinite(data))
        assert np.all(data >= 0)

        print("Shape:", data.shape)
        print("Data type:", data.dtype)
        print("Product:", header["PRODTYPE"])
        print("Turbulence:", header["TURB"])
        print("Telescope diameter:", header["DIAMETER"])
        print("Pixel scale:", header["PIXSCALE"])
        print("Random seed:", header["RANDSEED"])

        # Verify stored FITS checksums.
        for hdu in hdul:
            assert hdu.verify_checksum() == 1
            assert hdu.verify_datasum() == 1

        print("Checksums: PASSED")

        # Inspect spectral coordinates.
        wavelengths = hdul["WAVELENGTHS"].data

        np.testing.assert_allclose(
            wavelengths["WAVELENGTH"],
            [335, 356, 434, 553, 708, 858, 956, 1042]
        )

        print("\nWavelengths:")
        print(wavelengths)

        # Inspect exact stellar positions.
        print("\nStellar positions:")
        print(hdul["SOURCES"].data)

        # Inspect relative stellar powers.
        print("\nSource powers:")
        print(hdul["SOURCE_POWERS"].data)

        # Temporal metadata exists only for speckle.
        if product == "speckle":

            times = hdul["TIMES"].data["TIME"]

            np.testing.assert_allclose(
                times,
                np.arange(5) * 0.05
            )

            print("\nSnapshot times:", times)

        else:
            assert "TIMES" not in hdul

        print("\nValidation: PASSED")

print("\nAll FITS products passed validation.")
