from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np

folder = "output/example_system"

diffraction = fits.getdata(
    f"{folder}/diffraction_limited.fits"
)

with fits.open(f"{folder}/speckle.fits") as hdul:
    speckle = hdul[0].data
    times = hdul["TIMES"].data["TIME"]

print("Speckle shape:", speckle.shape)
print("Snapshot times:", times)

bands = ["s", "u", "b", "v", "w", "x", "p", "z"]

fig, axes = plt.subplots(
    len(times) + 1, 8,
    figsize=(16, 12)
)

for band in range(8):

    axes[0, band].imshow(
        diffraction[band],
        origin="lower",
        cmap="inferno"
    )

    axes[0, band].set_title(bands[band])

    # Use the same intensity scale across all
    # temporal frames within each wavelength.
    vmax = speckle[:, band].max()

    for frame in range(len(times)):

        axes[frame + 1, band].imshow(
            speckle[frame, band],
            origin="lower",
            cmap="inferno",
            vmin=0,
            vmax=vmax
        )

axes[0, 0].set_ylabel("Diffraction limited")

for frame, time in enumerate(times):
    axes[frame + 1, 0].set_ylabel(
        f"Frame {frame}\n{time * 1000:.0f} ms"
    )

for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])

plt.tight_layout()
plt.title("Show 40 images")
plt.show()