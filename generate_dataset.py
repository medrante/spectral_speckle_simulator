
"""
Generate a synthetic multispectral speckle imaging dataset.

Each stellar system shares the same telescope configuration
while varying stellar identities, binary geometry, and
atmospheric realizations.
"""

from pathlib import Path
from time import perf_counter

from src.config import SimulationConfig
from src.photometry import load_catalog, load_bands
from src.optics import initialize_optics
from src.dataset import generate_dataset, generate_metadata
from src.simulation import run_simulation


def main():
    """Generate and export a complete stellar imaging dataset."""

    start = perf_counter()

    # Dataset configuration

    # Change config.py if we want to make changes
    config = SimulationConfig()

    output_dir = Path("output/dataset")

    # Prevent accidental overwriting or mixing of datasets
    # generated using different simulation configurations.
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Dataset directory is not empty: {output_dir}"
        )

    # Stellar catalog and spectral bands

    # Load photometric resources once and reuse them
    # throughout the dataset generation process.
    catalog = load_catalog()
    wavelengths = load_bands()

    # Generate individual stellar-system configurations,
    # including stellar identities, binary separations,
    # position angles, and atmospheric random seeds.
    systems = generate_dataset(catalog, config)

    if not systems:
        raise ValueError("No stellar systems were generated.")

    total_systems = len(systems)

    # Shared optical resources

    # Initialize the telescope pupil, aperture, focal grid,
    # and Fraunhofer propagator only once.
    #
    # All stellar systems share the same optical properties,
    # avoiding redundant initialization during simulation.
    optics = initialize_optics(config)

    # Dataset metadata
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Generate a manifest containing the ground-truth
    # properties and configuration of each stellar system.
    metadata = generate_metadata(systems, catalog)

    metadata_path = output_dir / "metadata.csv"

    metadata.to_csv(
        metadata_path,
        index=False
    )

    # Dataset generation
    print(f"\nGenerating {total_systems} stellar systems.")
    print(f"Spectral bands: {len(wavelengths)}")
    print(f"Speckle frames per system: {config.num_frames}")
    print(f"Output directory: {output_dir}\n")

    for i, system in enumerate(systems, start=1):

        print(
            f"[{i}/{total_systems}] {system.system_id}",
            end=" | "
        )

        # Create a separate output directory for each
        # stellar system and its associated imaging products.
        system_dir = output_dir / system.system_id

        # Reuse the shared optical and photometric resources.
        # Each system generates its own stellar wavefronts
        # and independently seeded atmospheric layer.
        run_simulation(
            system.config,
            system_dir,
            catalog,
            wavelengths,
            optics
        )

    # Performance summary
    elapsed = perf_counter() - start
    average_runtime = elapsed / total_systems

    print("\nDataset generation complete.")
    print(f"Total systems: {total_systems}")
    print(f"Total runtime: {elapsed:.2f} s")
    print(f"Average runtime per system: {average_runtime:.2f} s")
    print(f"Dataset directory: {output_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
