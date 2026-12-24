from pathlib import Path

import matplotlib.pyplot as plt
from astropy.io import fits

# Select the stellar system
# Change this to path for the system we want to visualize
system_dir = Path("output/dataset/binary_001")

# Load imaging products
ground_truth = fits.getdata(system_dir / "ground_truth.fits")
diffraction = fits.getdata(system_dir / "diffraction_limited.fits")
speckle = fits.getdata(system_dir / "speckle.fits")

# Load spectral information
with fits.open(system_dir / "speckle.fits") as hdul:
    bands = hdul["WAVELENGTHS"].data["BAND"]
    wavelengths = hdul["WAVELENGTHS"].data["WAVELENGTH"]

# Select imaging products
images = [ground_truth, diffraction, speckle[4]]
labels = ["Ground truth", "Diffraction limited", "Speckle (200 ms)"]

# Create the figure
fig, axes = plt.subplots(3, 8, figsize=(14, 5))

for i, cube in enumerate(images):
    for j, band in enumerate(bands):
        ax = axes[i, j]
        ax.imshow(cube[j], cmap="inferno", origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])

        if i == 0:
            ax.set_title(f"{band}\n{wavelengths[j]:.0f} nm")

        if j == 0:
            ax.set_ylabel(labels[i])

plt.tight_layout()
plt.savefig(system_dir / "multispectral_comparison.png",
            dpi=300, bbox_inches="tight")
plt.show()