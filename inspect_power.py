
import matplotlib.pyplot as plt
import numpy as np

from src.config import SimulationConfig
from src.photometry import BANDS
from src.simulation import run_simulation


def main():

    config = SimulationConfig(
        star_a_id="SA94_06",
        star_b_id="SA94_07",

        separation_arcsec=0.10,

        enable_turbulence=True,

        save_ground_truth=True,
        save_diffraction_limited=True,
        save_long_exposure=True,
        save_speckle=True,

        save_figures=False,

        long_exposure_time=0.1,
        long_exposure_time_step=0.005,

        num_exposures=20,
        exposure_time=0.005
    )

    result = run_simulation(
        config,
        export_fits=False
    )

    wavelengths = result["wavelengths"] * 1e9

    diagnostics = result["power_diagnostics"]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for name, summary in diagnostics.items():

        mean = summary["mean_fraction"] * 100

        label = name.replace("_", " ").title()

        ax.plot(
            wavelengths,
            mean,
            marker="o",
            label=label
        )

        if name == "speckle":

            std = summary["std_fraction"] * 100

            ax.fill_between(
                wavelengths,
                mean - std,
                mean + std,
                alpha=0.15
            )

    ax.axhline(
        100,
        linestyle="--",
        color="gray",
        label="Input power"
    )

    ax.set_xticks(wavelengths)

    ax.set_xticklabels([
        f"{band}\n{wavelength:.0f}"
        for band, wavelength
        in zip(BANDS, wavelengths)
    ])

    ax.set_xlabel("Spectral band / Wavelength (nm)")

    ax.set_ylabel("Captured power (%)")

    ax.set_title(
        "Spectral Captured-Power Comparison"
    )

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.25)

    ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()