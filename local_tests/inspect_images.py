from astropy.io import fits
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("output/example_system")

truth = fits.getdata(folder / "ground_truth.fits")
diffraction = fits.getdata(folder / "diffraction_limited.fits")

print("Ground truth:", truth.shape)
print("Diffraction limited:", diffraction.shape)

bands = ["s", "u", "b", "v", "w", "x", "p", "z"]

fig, axes = plt.subplots(2, 8, figsize=(16, 5))

for i, band in enumerate(bands):
    axes[0, i].imshow(truth[i], origin="lower", cmap="inferno")
    axes[1, i].imshow(diffraction[i], origin="lower", cmap="inferno")

    axes[0, i].set_title(band)
    axes[0, i].axis("off")
    axes[1, i].axis("off")

fig.text(0.02, 0.70, "Ground truth", rotation=90)
fig.text(0.02, 0.25, "Diffraction limited", rotation=90)

plt.tight_layout(rect=[0.04, 0, 1, 1])
plt.show()