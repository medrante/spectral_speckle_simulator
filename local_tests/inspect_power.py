from astropy.io import fits
import numpy as np

folder = "output/example_system"

truth = fits.getdata(f"{folder}/ground_truth.fits")

with fits.open(f"{folder}/speckle.fits") as hdul:
    speckle = hdul[0].data
    times = hdul["TIMES"].data["TIME"]

# Verify dimensions and numerical validity.
assert speckle.shape == (5, 8, 128, 128)
assert np.all(np.isfinite(speckle))
assert np.all(speckle >= 0)

np.testing.assert_allclose(
    times, np.arange(5) * 0.05
)

# Calculate captured power per frame and wavelength.
input_power = truth.sum(
    axis=(-2, -1), dtype=np.float64
)

captured_power = speckle.sum(
    axis=(-2, -1), dtype=np.float64
)

fraction = captured_power / input_power

print("Speckle shape:", speckle.shape)
print("Snapshot times:", times)

print("\nBand | Mean power | Min power | Max power")

for i, band in enumerate("subvwxpz"):
    values = fraction[:, i] * 100

    print(
        f"{band:4} | "
        f"{values.mean():9.2f}% | "
        f"{values.min():8.2f}% | "
        f"{values.max():8.2f}%"
    )

# Measure temporal correlation between consecutive
# frames in the reference V band.
print("\nConsecutive V-band frame correlations:")

for i in range(len(times) - 1):

    correlation = np.corrcoef(
        speckle[i, 3].ravel(),
        speckle[i + 1, 3].ravel()
    )[0, 1]

    print(f"Frame {i} -> {i+1}: {correlation:.4f}")