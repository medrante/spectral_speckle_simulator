from pathlib import Path

from src.config import SimulationConfig
from src.photometry import load_catalog

from src.dataset import (
    generate_dataset,
    generate_metadata
)


def main():

    config = SimulationConfig(
        num_single_systems=10,
        num_binary_systems=10,
        dataset_seed=42
    )

    catalog = load_catalog()

    print(f"Catalog stars: {len(catalog)}")

    systems = generate_dataset(
        catalog,
        config
    )

    metadata = generate_metadata(
        systems,
        catalog
    )

    output_dir = Path("output/dataset")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata.to_csv(
        output_dir / "metadata.csv",
        index=False
    )

    print("\nDataset summary:")

    print(
        metadata["system_type"].value_counts()
    )

    print(f"\nTotal systems: {len(systems)}")

    print("\nGenerated configurations:")

    print(
        metadata[
            [
                "system_id",
                "star_a_id",
                "star_b_id",
                "separation_arcsec",
                "position_angle_deg"
            ]
        ].to_string(index=False)
    )

    print("\nMetadata saved successfully.")


if __name__ == "__main__":
    main()