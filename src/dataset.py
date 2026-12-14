from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

from src.config import SimulationConfig

# Define a stellar system
# Determines whether a binary or not
@dataclass
class StellarSystem:

    system_id: str
    config: SimulationConfig

    @property
    def label(self):
        return int(self.config.star_b_id is not None)

    @property
    def system_type(self):
        return "binary" if self.label == 1 else "single"

# Function to create a single star system
def generate_single_systems(
    catalog,
    base_config,
    rng
):
    """Generate randomly selected single-star systems."""

    star_ids = catalog["star_id"].to_numpy()

    num_systems = base_config.num_single_systems

    if not 0 <= num_systems <= len(star_ids):
        raise ValueError(
            "Invalid number of single-star systems."
        )

    selected_stars = rng.choice(
        star_ids,
        size=num_systems,
        replace=False
    )

    systems = []

    for i, star_id in enumerate(selected_stars):

        config = replace(
            base_config,
            star_a_id=str(star_id),
            star_b_id=None,
            separation_arcsec=0.0,
            position_angle_deg=0.0,
            random_seed=int(rng.integers(0, 2**32))
        )

        system = StellarSystem(
            system_id=f"single_{i+1:03d}",
            config=config
        )

        systems.append(system)

    return systems

def generate_binary_systems(
    catalog,
    base_config,
    rng
):
    """Generate randomized synthetic binary systems."""

    stars = catalog.set_index("star_id")

    pairs = list(
        combinations(stars.index, 2)
    )

    num_systems = base_config.num_binary_systems

    if not 0 <= num_systems <= len(pairs):
        raise ValueError(
            "Invalid number of binary systems."
        )

    if not (
        0 < base_config.min_separation_arcsec
        <= base_config.max_separation_arcsec
    ):
        raise ValueError("Invalid separation range.")

    selected_indices = rng.choice(
        len(pairs),
        size=num_systems,
        replace=False
    )

    systems = []

    for i, index in enumerate(selected_indices):

        star_a, star_b = pairs[index]

        # Brighter V-band star becomes Star A.
        if stars.loc[star_a, "V"] > stars.loc[star_b, "V"]:
            star_a, star_b = star_b, star_a

        separation = rng.uniform(
            base_config.min_separation_arcsec,
            base_config.max_separation_arcsec
        )

        angle = rng.uniform(0.0, 360.0)

        config = replace(
            base_config,
            star_a_id=str(star_a),
            star_b_id=str(star_b),
            separation_arcsec=float(separation),
            position_angle_deg=float(angle),
            random_seed=int(rng.integers(0, 2**32))
        )

        system = StellarSystem(
            system_id=f"binary_{i+1:03d}",
            config=config
        )

        systems.append(system)

    return systems

def generate_dataset(catalog, base_config):
    """Generate a reproducible collection of stellar systems."""

    rng = np.random.default_rng(
        base_config.dataset_seed
    )

    singles = generate_single_systems(
        catalog,
        base_config,
        rng
    )

    binaries = generate_binary_systems(
        catalog,
        base_config,
        rng
    )

    systems = singles + binaries

    rng.shuffle(systems)

    return systems

def generate_metadata(systems, catalog):
    """Generate ground-truth metadata for all systems."""

    stars = catalog.set_index("star_id")

    records = []

    for system in systems:

        config = system.config

        delta_v = None
        flux_ratio_v = 0.0

        if system.label == 1:

            mag_a = float(
                stars.loc[config.star_a_id, "V"]
            )

            mag_b = float(
                stars.loc[config.star_b_id, "V"]
            )

            delta_v = mag_b - mag_a

            flux_ratio_v = 10 ** (-0.4 * delta_v)

        records.append({
            "system_id": system.system_id,
            "system_type": system.system_type,
            "label": system.label,

            "star_a_id": config.star_a_id,
            "star_b_id": config.star_b_id,

            "separation_arcsec": (
                config.separation_arcsec
                if system.label == 1 else None
            ),

            "separation_lod": (
                config.separation_lod
                if system.label == 1 else None
            ),

            "position_angle_deg": (
                config.position_angle_deg
                if system.label == 1 else None
            ),

            "delta_v": delta_v,
            "flux_ratio_v": flux_ratio_v,

            "seeing_arcsec": config.seeing_arcsec,
            "random_seed": config.random_seed,
            "flux_normalization": config.flux_normalization
        })

    return pd.DataFrame(records)