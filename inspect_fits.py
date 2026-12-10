
import matplotlib.pyplot as plt
from astropy.io import fits

with fits.open("output/test_speckle.fits") as hdul:

    image = hdul[0].data[0, 3]

    wavelength = hdul["WAVELENGTHS"].data[
        "WAVELENGTH"
    ][3]

    plt.imshow(
        np.sqrt(image / image.max()),
        origin="lower",
        cmap="inferno"
    )

    plt.title(
        f"Frame 0 — {wavelength:.0f} nm"
    )

    plt.colorbar(label="Display intensity")
    plt.show()