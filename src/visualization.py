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


def plot_imaging_products(
    products,
    wavelengths,
    config,
    filename,
    zoom=None
):
    """Compare all available multispectral imaging products.

    Rows represent imaging products.
    Columns represent spectral bands.

    Propagated images share a display scale within
    each spectral band. Ground truth uses its own scale.
    """

    rows = []

    if "ground_truth" in products:

        rows.append((
            "Ground truth",
            products["ground_truth"]
        ))

    if "diffraction_limited" in products:

        rows.append((
            "Diffraction-limited",
            products["diffraction_limited"]
        ))

    if "long_exposure" in products:

        rows.append((
            "Long exposure",
            products["long_exposure"]
        ))

    if "speckle" in products:

        speckle_mean = np.mean(
            products["speckle"],
            axis=0,
            dtype=np.float64
        )

        rows.append((
            "Mean speckle",
            speckle_mean
        ))

    if not rows:

        raise ValueError(
            "No imaging products to display."
        )

    n_rows = len(rows)

    n_bands = len(wavelengths)

    fig, axes = plt.subplots(
        n_rows,
        n_bands,
        figsize=(2.4 * n_bands, 2.6 * n_rows),
        squeeze=False
    )

    extent = get_extent(config)

    half_fov = config.field_of_view_arcsec / 2

    if zoom is None:

        zoom = half_fov

    else:

        zoom = min(zoom, half_fov)

    for i in range(n_bands):

        # Shared scale for propagated images.

        propagated_max = max(
            (
                float(cube[i].max())
                for label, cube in rows
                if label != "Ground truth"
            ),
            default=0.0
        )

        for row_index, (label, cube) in enumerate(rows):

            ax = axes[row_index, i]

            image = cube[i]

            vmax = float(np.max(image))
            # if label == "Ground truth":

            #     vmax = float(image.max())

            # else:

            #     vmax = propagated_max

            ax.imshow(
                display_stretch(image, vmax),
                origin="lower",
                cmap="inferno",
                extent=extent,
                interpolation="nearest",
                vmin=0,
                vmax=1
            )

            ax.set_xlim(-zoom, zoom)
            ax.set_ylim(-zoom, zoom)

            ax.set_xticks([])
            ax.set_yticks([])

            if row_index == 0:

                ax.set_title(
                    f"{BANDS[i]}\n"
                    f"{wavelengths[i] * 1e9:.0f} nm"
                )

            if i == 0:

                ax.set_ylabel(label)

    system_name = config.star_a_id

    if config.star_b_id is not None:

        system_name += f" + {config.star_b_id}"

    fig.suptitle(
        f"Multispectral Imaging — {system_name}\n"
        f"Field of view shown: {2 * zoom:.3f} arcsec",
        fontsize=14
    )

    fig.text(
        0.5,
        0.01,
        "Square-root stretch | Independent display scale per image",
        ha="center",
        fontsize=9
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.94]
    )

    return save_figure(fig, filename)


def plot_stellar_spectra(
    wavelengths,
    power_a,
    power_b,
    config,
    filename
):
    """Plot relative input stellar powers. Allows us to see spectral differences
    before atmospheric turbulence and diffraction"""

    wavelengths_nm = wavelengths * 1e9

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    ax.plot(
        wavelengths_nm,
        power_a,
        "o-",
        label=config.star_a_id
    )

    if config.star_b_id is not None:

        ax.plot(
            wavelengths_nm,
            power_b,
            "s-",
            label=config.star_b_id
        )

        ax.plot(
            wavelengths_nm,
            power_a + power_b,
            "--",
            label="Combined system"
        )

    ax.set_xticks(wavelengths_nm)

    ax.set_xticklabels([
        f"{band}\n{wavelength:.0f}"
        for band, wavelength in zip(
            BANDS,
            wavelengths_nm
        )
    ])

    ax.set_xlabel(
        "Spectral band / Wavelength (nm)"
    )

    ax.set_ylabel("Relative input power")

    ax.set_yscale("log")

    ax.set_title(
        "Stellar Spectral Powers\n"
        f"Normalization: {config.flux_normalization}"
    )

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    return save_figure(fig, filename)


def plot_captured_power(
    diagnostics,
    wavelengths,
    filename
):
    """Compare captured power across imaging products."""

    wavelengths_nm = wavelengths * 1e9

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    for name, summary in diagnostics.items():

        mean = summary["mean_fraction"] * 100

        label = name.replace("_", " ").title()

        line, = ax.plot(
            wavelengths_nm,
            mean,
            marker="o",
            label=label
        )

        if name == "speckle":

            std = summary["std_fraction"] * 100

            ax.fill_between(
                wavelengths_nm,
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.15
            )

    ax.axhline(
        100,
        linestyle="--",
        color="gray",
        label="Input power"
    )

    ax.set_xticks(wavelengths_nm)

    ax.set_xticklabels([
        f"{band}\n{wavelength:.0f}"
        for band, wavelength in zip(
            BANDS,
            wavelengths_nm
        )
    ])

    ax.set_xlabel(
        "Spectral band / Wavelength (nm)"
    )

    ax.set_ylabel("Captured power (%)")

    ax.set_title(
        "Spectral Captured-Power Comparison"
    )

    ax.set_ylim(bottom=0)

    ax.grid(alpha=0.25)

    ax.legend()

    fig.tight_layout()

    return save_figure(fig, filename)


def generate_simulation_figures(
    products,
    wavelengths,
    power_a,
    power_b,
    times,
    diagnostics,
    config,
    output_dir,
    overwrite=False
):
    """Generate figures for all available imaging products."""

    output_dir = Path(output_dir)

    filenames = {
        "multispectral_comparison":
            output_dir / "multispectral_comparison.png",

        "stellar_spectra":
            output_dir / "stellar_spectra.png",

        "captured_power":
            output_dir / "captured_power.png"
    }

    if config.star_b_id is not None:

        filenames["stellar_contrast"] = (
            output_dir / "stellar_contrast.png"
        )

    if "speckle" in products:

        filenames["temporal_sequence"] = (
            output_dir / "temporal_sequence.png"
        )

        filenames["temporal_average"] = (
            output_dir / "temporal_average.png"
        )

    # Protect existing figures.

    if not overwrite:

        for filename in filenames.values():

            if filename.exists():

                raise FileExistsError(
                    f"Figure already exists: {filename}"
                )

    paths = {}

    print("\nGenerating simulation figures...")

    paths["multispectral_comparison"] = (
        plot_imaging_products(
            products,
            wavelengths,
            config,
            filenames["multispectral_comparison"]
        )
    )

    paths["stellar_spectra"] = (
        plot_stellar_spectra(
            wavelengths,
            power_a,
            power_b,
            config,
            filenames["stellar_spectra"]
        )
    )

    paths["captured_power"] = (
        plot_captured_power(
            diagnostics,
            wavelengths,
            filenames["captured_power"]
        )
    )

    if config.star_b_id is not None:

        paths["stellar_contrast"] = (
            plot_stellar_contrast(
                wavelengths,
                power_a,
                power_b,
                filenames["stellar_contrast"]
            )
        )

    if "speckle" in products:

        data = products["speckle"]

        zoom = config.field_of_view_arcsec / 2

        paths["temporal_sequence"] = (
            plot_temporal_sequence(
                data,
                wavelengths,
                times,
                config,
                filenames["temporal_sequence"],
                zoom=zoom
            )
        )

        paths["temporal_average"] = (
            plot_temporal_average(
                data,
                wavelengths,
                config,
                filenames["temporal_average"],
                zoom=zoom
            )
        )

    for path in paths.values():

        print(f"Saved: {path}")

    return paths
