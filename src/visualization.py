from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.photometry import BANDS


def get_extent(config):
    """Return angular image boundaries in arcseconds."""

    half_fov = config.field_of_view_arcsec / 2

    return [
        -half_fov, half_fov,
        -half_fov, half_fov
    ]


def display_stretch(image, vmax):
    """Apply a square-root stretch for visualization."""

    if vmax <= 0:
        return np.zeros_like(image)

    return np.sqrt(
        np.clip(image / vmax, 0, 1)
    )


def save_figure(fig, filename):
    """Save a figure without modifying the simulation data."""

    filename = Path(filename)

    filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    return filename


def plot_stellar_contrast(
    wavelengths,
    power_a,
    power_b,
    filename
):
    """Plot the relative brightness of both stars."""

    fig, ax = plt.subplots(figsize=(8, 5))

    wavelengths_nm = wavelengths * 1e9

    ax.plot(
        wavelengths_nm,
        power_b / power_a,
        "o-",
        label="Star B / Star A"
    )

    ax.axhline(
        1.0,
        linestyle="--",
        color="gray",
        label="Equal brightness"
    )

    for i, band in enumerate(BANDS):

        ax.annotate(
            band,
            (wavelengths_nm[i], power_b[i] / power_a[i]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center"
        )

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Relative stellar power (B/A)")
    ax.set_title("Wavelength-Dependent Stellar Contrast")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    return save_figure(fig, filename)


def plot_multispectral_comparison(
    clean_cube,
    speckle_cube,
    wavelengths,
    config,
    filename,
    zoom=1.0
):
    """Compare diffraction-limited and turbulent images."""

    n_bands = len(wavelengths)

    fig, axes = plt.subplots(
        2, n_bands,
        figsize=(2.5 * n_bands, 6),
        squeeze=False
    )

    extent = get_extent(config)

    for i in range(n_bands):

        vmax = max(
            clean_cube[i].max(),
            speckle_cube[i].max()
        )

        for row, cube in enumerate(
            [clean_cube, speckle_cube]
        ):

            axes[row, i].imshow(
                display_stretch(cube[i], vmax),
                origin="lower",
                cmap="inferno",
                extent=extent,
                vmin=0,
                vmax=1
            )

            axes[row, i].set_xlim(-zoom, zoom)
            axes[row, i].set_ylim(-zoom, zoom)

            axes[row, i].set_xticks([])
            axes[row, i].set_yticks([])

        axes[0, i].set_title(
            f"{BANDS[i]}: {wavelengths[i]*1e9:.0f} nm"
        )

    axes[0, 0].set_ylabel("Diffraction limited")
    axes[1, 0].set_ylabel("Atmospheric turbulence")

    fig.suptitle("Multispectral Speckle Imaging")
    fig.tight_layout()

    return save_figure(fig, filename)


def plot_temporal_sequence(
    data,
    wavelengths,
    times,
    config,
    filename,
    band_index=3,
    max_frames=6,
    zoom=1.0
):
    """Display successive speckle frames in one band."""

    n_frames = min(max_frames, len(times))

    fig, axes = plt.subplots(
        1, n_frames,
        figsize=(3 * n_frames, 4),
        squeeze=False
    )

    images = data[:n_frames, band_index]

    vmax = images.max()

    for i, ax in enumerate(axes.flat):

        ax.imshow(
            display_stretch(images[i], vmax),
            origin="lower",
            cmap="inferno",
            extent=get_extent(config),
            vmin=0,
            vmax=1
        )

        ax.set_title(
            f"t = {times[i]*1000:.0f} ms"
        )

        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(-zoom, zoom)

        ax.set_xlabel("x (arcsec)")
        ax.set_ylabel("y (arcsec)")

    fig.suptitle(
        f"Speckle Evolution — "
        f"{wavelengths[band_index]*1e9:.0f} nm"
    )

    fig.tight_layout()

    return save_figure(fig, filename)


def plot_temporal_average(
    data,
    wavelengths,
    config,
    filename,
    band_index=3,
    zoom=1.0
):
    """Compare one snapshot with the temporal mean."""

    snapshot = data[0, band_index]

    average = np.mean(
        data[:, band_index],
        axis=0,
        dtype=np.float64
    )

    vmax = max(snapshot.max(), average.max())

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4)
    )

    for ax, image, title in zip(
        axes,
        [snapshot, average],
        [
            "Single snapshot",
            f"Mean of {data.shape[0]} snapshots"
        ]
    ):

        ax.imshow(
            display_stretch(image, vmax),
            origin="lower",
            cmap="inferno",
            extent=get_extent(config),
            vmin=0,
            vmax=1
        )

        ax.set_title(title)

        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(-zoom, zoom)

        ax.set_xlabel("x (arcsec)")
        ax.set_ylabel("y (arcsec)")

    fig.suptitle(
        f"Temporal Averaging — "
        f"{wavelengths[band_index]*1e9:.0f} nm"
    )

    fig.tight_layout()

    return save_figure(fig, filename)