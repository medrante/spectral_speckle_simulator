import matplotlib.pyplot as plt

from src.config import SimulationConfig
from src.optics import create_focal_grid

from src.simulation import prepare_stellar_sources

from src.ground_truth import (
    generate_ground_truth_cube
)

from src.visualization import get_extent


def main():

    config = SimulationConfig(
        star_a_id="SA94_06",
        star_b_id="SA94_07",
        separation_arcsec=0.10,
        position_angle_deg=45.0
    )

    focal = create_focal_grid(config)

    wavelengths, power_a, power_b = (
        prepare_stellar_sources(config)
    )

    cube = generate_ground_truth_cube(
        config,
        focal,
        wavelengths,
        power_a,
        power_b
    )

    fig, axes = plt.subplots(
        2, 4,
        figsize=(14, 7)
    )

    for i, ax in enumerate(axes.flat):

        ax.imshow(
            cube[i],
            origin="lower",
            cmap="inferno",
            extent=get_extent(config),
            interpolation="nearest"
        )

        ax.set_title(
            f"{wavelengths[i] * 1e9:.0f} nm"
        )

        ax.set_xlim(-0.15, 0.15)
        ax.set_ylim(-0.15, 0.15)

        ax.set_xlabel("x (arcsec)")
        ax.set_ylabel("y (arcsec)")

    fig.suptitle(
        "Multispectral Ground Truth"
    )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()