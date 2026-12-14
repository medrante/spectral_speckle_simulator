import pandas as pd
import matplotlib.pyplot as plt


metadata = pd.read_csv(
    "output/dataset/metadata.csv"
)

binaries = metadata[
    metadata["label"] == 1
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4)
)

axes[0].hist(
    binaries["separation_arcsec"],
    bins=10,
    edgecolor="black"
)

axes[0].set_xlabel("Separation (arcsec)")
axes[0].set_ylabel("Number of systems")
axes[0].set_title("Binary Separations")


axes[1].hist(
    binaries["delta_v"],
    bins=10,
    edgecolor="black"
)

axes[1].set_xlabel("Magnitude difference")
axes[1].set_title("Binary Contrast")


axes[2].scatter(
    binaries["separation_lod"],
    binaries["flux_ratio_v"]
)

axes[2].axvline(
    1.22,
    linestyle="--",
    label="Rayleigh criterion"
)

axes[2].set_xlabel("Separation (λ/D)")
axes[2].set_ylabel("V-band flux ratio")
axes[2].set_yscale("log")
axes[2].set_title("Detection Difficulty")
axes[2].legend()

plt.tight_layout()
plt.show()